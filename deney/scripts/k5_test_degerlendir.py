#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_test_degerlendir.py — K5 kilitli TEST degerlendirmesi (dondurulmus, val-secimli ckpt/best.pt; YENIDEN EGITIM YOK)
ve onun boru hatti kaniti olan VAL yeniden-uretimi.

Iki mod:
  --split val | resmi_val   (DOGRULAMA; kilit gerekmez) — kaynak kosumun ckpt'si ayni on-isleme ile yeniden degerlendirilir;
        metrics.json YAZILMAZ (leaderboard'a satir girmez). Cikti: --cikti CSV (kaynak val_bacc'si ile fark, argmax uyumu,
        val_pred.csv olasiliklarina max |fark|). Goruntu kaynagi: --goruntu onbellek (egitimdeki memmap) ya da jpeg
        (test yolunun aynisi: JPEG -> onbellek_olustur._isle ile ayni boyuta BICUBIC -> ayni degerlendirme donusumu).
        Bu modda surec bir audit kancasi kurar: adinda 'test.csv' / 'Task3_Test_' gecen dosya ACILAMAZ (PermissionError).
  --split test              (K5 TEK ACILIS) — yalniz su kosullarla: --kilit-ac K5-TEST-TEK-ACILIS, sonuclar/k5-protokol.md
        mevcut, --run-dir adi '<id>_<kaynak_varyant>-test_s<kaynak_seed>' (kosum.py: --varyant <kaynak>-test --seed <s>),
        ayni kaynak icin daha once basarili test kosumu yok (yoksa --ikinci-acilis-beyan "<gerekce>" zorunlu; D1 beyan).
        test.csv sha256'si data/splits/isic2018_seed42.json ile dogrulanir. Ciktilar {RUN_DIR} altinda:
          metrics.json              test_bacc (ANA), test_auc_makro, test_acc, test_f1_makro, test_nll, test_ece,
                                    test_recall_<C>, test_auc_<C>; metadata'li kollarda test_bacc_meta_maskeli /
                                    _yas_maskeli / _cinsiyet_maskeli / _konum_maskeli (+ auc); egitim_sure_sn (kaynak),
                                    degerlendirme_sure_sn, param_sayisi, cihaz, alt_grup (sinif recall/AUC; metadata'li
                                    kollarda yas-eksik alt grubu; kaynak (dataset sutunu) alt gruplari — YALNIZ RAPOR, modele girmez)
          test_pred.csv             image_id, gercek, tahmin, p_* (R.tahmin_csv bicimi); metadata'li: test_pred_<mod>.csv
          degerlendirme_config.json kaynak run id, ckpt sha256, on-isleme (onbellek kisa kenar / boyut, img, donusum dizgesi),
                                    metadata kodlama ozeti + test eksiklik sayimlari, test.csv sha256, betik sha256
        Test goruntuleri JPEG'den okunur ve egitim onbellegiyle AYNI fonksiyonla (onbellek_olustur._isle) ayni boyuta
        (kaynagin onbellek_meta.boyut_wh) getirilir -> ayri bir test onbellegine GEREK YOK (val'de bit-bit esdegerlik
        k5_birim_kontrol K3c'de gosterilir).

Model kaynagin kendisinden kurulur: rakip_config.json (model, img, drop, onbellek_meta, data_cfg, degerlendirme_donusumu dizgesi
— yeniden kurulan donusum dizgesi BIREBIR ayni olmali), meta_config.json varsa H09 MetaFuzyon (varyantlar/h09-metadata-fuzyon/
kos.py MODUL olarak; kodlayici yalniz train.csv'den, kaynaktaki oznitelik/mu/sigma ile esit olmali), ckpt/best.pt (strict).
Cihaz: cuda'da AMP (egitimdeki degerlendirme ile ayni: float16 autocast + channels_last); cpu'da float32.

Kullanim (WS kokunden):
  # dogrulama (yerel CPU)
  python scripts/k5_test_degerlendir.py degerlendir --kaynak 20261201-133702_baseline_s0 --split val --cihaz cpu \
      --cikti sonuclar/k5-val-yeniden-uretim.csv
  # plan: kol x seed -> kaynak kosum, ckpt varligi/sha256, kosum.py komutlari (calistirmaz)
  python scripts/k5_test_degerlendir.py plan [--cihaz cuda] [--liste-csv sonuclar/k5-ckpt-listesi.csv]
  # TEST (yalniz sef, kilit acildiktan sonra; kosum.py damgasiyla):
  python ../SK/kosum.py --kok . --varyant baseline-test --seed 0 --ebeveyn 20261201-133702_baseline_s0 -- \
      python scripts/k5_test_degerlendir.py degerlendir --kaynak 20261201-133702_baseline_s0 --split test \
      --run-dir {RUN_DIR} --kilit-ac K5-TEST-TEK-ACILIS --cihaz cuda
scripts/rakip_kos.py, scripts/onbellek_olustur.py, varyantlar/* ve rakip/ DEGISTIRILMEZ (yalniz modul olarak yuklenir).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))

KILIT_IFADESI = "K5-TEST-TEK-ACILIS"
PROTOKOL = WS / "sonuclar" / "k5-protokol.md"
YASAK_DESEN = ("test.csv", "Task3_Test_")  # dogrulama modlarinda acilamaz
H09_YOL = WS / "varyantlar" / "h09-metadata-fuzyon" / "kos.py"
OB_YOL = WS / "scripts" / "onbellek_olustur.py"
MASKE_MODLARI = ("tam", "hepsi_maskeli", "yas_maskeli", "cinsiyet_maskeli", "konum_maskeli")
MOD_EK = {"tam": "", "hepsi_maskeli": "_meta_maskeli", "yas_maskeli": "_yas_maskeli",
          "cinsiyet_maskeli": "_cinsiyet_maskeli", "konum_maskeli": "_konum_maskeli"}
TEST_RUN_DESEN = re.compile(r"^\d{8}-\d{6}_(?P<v>.+)-test_s(?P<s>\d+)$")

# K5 on-kayitli kollar (sonuclar/k5-protokol.md §1): ad -> (varyant, birincil seed'ler, ikincil seed'ler)
KOLLAR = {
    "baseline256": ("baseline", ["0", "1", "2"], []),
    "B384": ("baseline-onbellek384", ["0", "1", "2"], []),
    "H01": ("h01-la-kayip", ["0", "1", "2"], ["3", "4"]),
    "H05": ("h05-cozunurluk-384", ["0", "1", "2"], ["3", "4"]),
    "K": ("h05-abl-a-onbellek384-img224", ["0", "1", "2"], ["3", "4"]),
    "H09-384": ("h09-metadata-fuzyon-384", ["0", "1", "2"], []),
    "B384-meta": ("baseline-onbellek384-meta", ["0", "1", "2"], []),
    "H09@K": ("h09-metadata-fuzyon", ["0", "1", "2"], []),
}


# ───────────────────────── kilit / yardimcilar ─────────────────────────
def test_erisim_kilidi():
    """Dogrulama modlari: test dosyasi acma girisimi PermissionError ile kesilir (kanit: k5_birim_kontrol K4)."""
    def kanca(olay, arg):
        if olay == "open" and arg:
            yol = arg[0]
            if isinstance(yol, (str, bytes, os.PathLike)):
                s = os.fsdecode(yol)
                if any(d in s for d in YASAK_DESEN):
                    raise PermissionError(f"KILIT: dogrulama modunda test dosyasi acilamaz: {s}")
    sys.addaudithook(kanca)


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


def R_():
    import rakip_kos as R
    return R


def h09():
    return modul_yukle("h09_metadata_fuzyon_kos", H09_YOL)


def ob():
    return modul_yukle("onbellek_olustur_mod", OB_YOL)


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def oj(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def simdi():
    return datetime.now().isoformat(timespec="seconds")


# ───────────────────────── kaynak kosum ─────────────────────────
class Kaynak:
    def __init__(self, ad_veya_yol: str):
        p = Path(ad_veya_yol)
        self.dir = p if p.is_dir() else WS / "runs" / ad_veya_yol
        if not self.dir.is_dir():
            raise FileNotFoundError(f"kaynak kosum yok: {self.dir}")
        self.run_id = self.dir.name
        self.config = oj(self.dir / "config.json")
        self.rc = oj(self.dir / "rakip_config.json")
        self.metrics = oj(self.dir / "metrics.json")
        mc = self.dir / "meta_config.json"
        self.meta_config = oj(mc) if mc.exists() else None
        self.ckpt = self.dir / "ckpt" / "best.pt"
        self.varyant = self.config["varyant"]
        self.seed = str(self.config["seed"])
        d = self.dir / ".done"
        self.done = oj(d) if d.exists() else {}

    @property
    def metadata(self):
        return self.meta_config is not None

    @property
    def ob_meta(self):
        return self.rc.get("onbellek_meta") or {}

    def ozet(self):
        return {"kaynak_run_id": self.run_id, "kaynak_varyant": self.varyant, "kaynak_seed": self.seed,
                "kaynak_kuyruk": self.config.get("kuyruk"), "kaynak_asama": self.config.get("asama"),
                "kaynak_tam_protokol": self.metrics.get("tam_protokol"), "kaynak_val_bacc": self.metrics.get("val_bacc"),
                "kaynak_en_iyi_epoch": self.metrics.get("en_iyi_epoch"), "img": self.rc.get("img"),
                "model": self.rc.get("model"), "loss": self.rc.get("loss"),
                "onbellek_kisa_kenar": self.ob_meta.get("kisa_kenar"), "onbellek_boyut_wh": self.ob_meta.get("boyut_wh"),
                "metadata": self.metadata}


def model_kur(k: Kaynak, cihaz_ad="cpu"):
    """Kaynaktan model + degerlendirme donusumu; rakip_config ile tutarlilik denetimleri (uyusmazlik -> SystemExit)."""
    import timm
    import torch
    from timm.data import resolve_data_config
    R = R_()
    rc = k.rc
    if k.metadata:
        H = h09()
        model = H.model_kur(timm.create_model, rc["model"], False, len(R.SINIFLAR), drop_rate=rc["drop_rate"],
                            drop_path_rate=rc["drop_path_rate"])
    else:
        model = timm.create_model(rc["model"], pretrained=False, num_classes=len(R.SINIFLAR), drop_rate=rc["drop_rate"],
                                  drop_path_rate=rc["drop_path_rate"])
    if not k.ckpt.exists():
        raise FileNotFoundError(f"ckpt yok: {k.ckpt}")
    durum = torch.load(k.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(durum["state_dict"], strict=True)
    p = sum(x.numel() for x in model.parameters())
    if p != int(rc["param_sayisi"]):
        raise SystemExit(f"HATA: param_sayisi {p} != kaynak {rc['param_sayisi']}")
    data_cfg = resolve_data_config({}, model=model)
    dc = {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in data_cfg.items()}
    if dc != rc["data_cfg"]:
        raise SystemExit(f"HATA: data_cfg {dc} != kaynak {rc['data_cfg']}")
    tf = R.degerlendirme_donusumu(SimpleNamespace(img=int(rc["img"])), data_cfg)
    if str(tf) != rc["degerlendirme_donusumu"]:
        raise SystemExit(f"HATA: degerlendirme donusumu kaynaktan farkli:\n{tf}\n!=\n{rc['degerlendirme_donusumu']}")
    cihaz = torch.device("cuda:0" if cihaz_ad == "cuda" else "cpu")
    if cihaz.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("HATA: --cihaz cuda ama CUDA yok (sessiz CPU dususu yok)")
    model.to(cihaz)
    if cihaz.type == "cuda":
        # rakip_kos.py:404 ile ayni sayisal yol (egitimdeki val degerlendirmesi benchmark=True altinda yapildi).
        # 2026-12-03 R1 teshisi: benchmark kapaliyken baseline256 s0'da kaynakta fp16 ESIT (MEL=BKL=0.492360) olan
        # ISIC_0031890'da argmax degisti; duzeltme test acilmadan ONCE, esik degistirilmeden.
        # 2026-12-04 SAPMA-1 (kullanici karari, test acilmadan once; k5-protokol §SAPMA-1): benchmark=True calistirmalar
        # arasi belirlenimsizlik getirdi (K s0 −1.4e-4, jpeg≠onbellek sha). Test BELIRLENIMCI yolda yapilir.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model, tf, cihaz, {"ckpt_epoch": durum.get("epoch"), "param_sayisi": p}


def kodlayici_kur(k: Kaynak, splits: Path):
    """H09 kodlayicisi yalniz train.csv'den; kaynagin meta_config'i ile esit olmali."""
    R, H = R_(), h09()
    bek = oj(splits / "isic2018_seed42.json").get("dosyalar", {})
    kd = H.MetaKodlayici(R.split_oku(splits, "train", bek))
    mc = k.meta_config
    if kd.oznitelikler != mc["oznitelikler"] or abs(kd.yas_ort - mc["yas_ort_train"]) > 1e-9 \
            or abs(kd.yas_std - mc["yas_std_train"]) > 1e-9:
        raise SystemExit("HATA: yeniden kurulan metadata kodlayicisi kaynak meta_config'ten farkli")
    return kd


class JpegSpec:
    def __init__(self, veri_kok: Path, W: int, H: int):
        self.veri_kok, self.W, self.H = Path(veri_kok), int(W), int(H)


def _jpeg_sinifi():
    R = R_()

    class JpegKaynak(R.LezyonVeriOnbellek):
        """R.LezyonVeriOnbellek arayuzu; goruntu memmap yerine JPEG'den onbellek_olustur._isle ile (ayni boyut, BICUBIC)."""

        def __init__(self, satirlar, onbellek, donusum):
            self.satirlar, self.onbellek, self.donusum = satirlar, onbellek, donusum
            self.satir_no = list(range(len(satirlar)))
            self._arr = None

        def __getitem__(self, i):
            import numpy as np
            from PIL import Image
            r = self.satirlar[i]
            x = ob()._isle((str(self.onbellek.veri_kok / r["yol"]), self.onbellek.W, self.onbellek.H))
            return self.donusum(Image.fromarray(np.array(x))), int(r["label_idx"])

    return JpegKaynak


_SINIF = {}


def veri_kur(k: Kaynak, satirlar, tf, goruntu: str, onbellek: Path | None, veri_kok: Path, kd=None, mod="tam"):
    R = R_()
    obm = k.ob_meta
    if goruntu == "onbellek":
        if onbellek is None:
            raise SystemExit("HATA: --goruntu onbellek icin kaynagin kisa kenarina uygun onbellek klasoru gerekli")
        m = oj(Path(onbellek) / "onbellek.json")
        for alan in ("kisa_kenar", "boyut_wh", "split_sha256"):
            if m.get(alan) != obm.get(alan):
                raise SystemExit(f"HATA: onbellek {alan} {m.get(alan)} != kaynak {obm.get(alan)} ({onbellek})")
        temel, arg = R.LezyonVeriOnbellek, Path(onbellek)
    elif goruntu == "jpeg":
        W, H = obm["boyut_wh"]
        if "jpeg" not in _SINIF:
            _SINIF["jpeg"] = _jpeg_sinifi()
        temel, arg = _SINIF["jpeg"], JpegSpec(veri_kok, W, H)
    else:
        raise SystemExit(f"HATA: bilinmeyen goruntu kaynagi {goruntu}")
    if not k.metadata:
        if mod != "tam":
            raise SystemExit("HATA: maskeli mod yalniz metadata'li kollarda")
        return temel(satirlar, arg, tf)
    Hm = h09()
    if temel is R.LezyonVeriOnbellek:
        sinif = Hm.MetaVeriOnbellek
    else:
        if "jpeg_meta" not in _SINIF:  # MRO: MetaVeriOnbellek -> JpegKaynak -> LezyonVeriOnbellek
            _SINIF["jpeg_meta"] = type("JpegMetaVeri", (Hm.MetaVeriOnbellek, temel), {})
        sinif = _SINIF["jpeg_meta"]
    Hm.MetaVeriOnbellek.kodlayici = kd
    return sinif(satirlar, arg, tf, mod=mod)


def cihaz_etiketi(cihaz) -> str:
    """'cuda:0 belirlenimci' = SAPMA-1 yolu (cudnn.deterministic=True, benchmark=False); R1 yalniz bu satirlari sayar."""
    import torch
    det = cihaz.type == "cuda" and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    return str(cihaz) + (" belirlenimci" if det else "")


def tahmin(model, ds, cihaz, amp, eval_batch=128, workers=0):
    import torch
    R = R_()
    dl = torch.utils.data.DataLoader(ds, batch_size=eval_batch, shuffle=False, num_workers=workers,
                                     pin_memory=(cihaz.type == "cuda"), worker_init_fn=R.worker_tohum)
    return R.tahmin_et(model, dl, cihaz, amp)


def onbellek_sec(k: Kaynak, ob256: Path, ob384: Path):
    kk = int(k.ob_meta.get("kisa_kenar", 0))
    return {256: ob256, 384: ob384}.get(kk)


# ───────────────────────── dogrulama (val / resmi_val) ─────────────────────────
def val_pred_oku(yol: Path):
    import numpy as np
    with open(yol, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    R = R_()
    return [r["image_id"] for r in rows], np.array([[float(r[f"p_{c}"]) for c in R.SINIFLAR] for r in rows])


def dogrula(a, kaynak_ad):
    import numpy as np
    R = R_()
    k = Kaynak(kaynak_ad)
    t0 = time.time()
    splits = Path(a.splits)
    bek = oj(splits / "isic2018_seed42.json").get("dosyalar", {})
    satirlar = R.split_oku(splits, a.split, bek)
    model, tf, cihaz, bilgi = model_kur(k, a.cihaz)
    amp = bool(cihaz.type == "cuda" and a.amp)
    kd = kodlayici_kur(k, splits) if k.metadata else None
    ds = veri_kur(k, satirlar, tf, a.goruntu, onbellek_sec(k, Path(a.onbellek_256), Path(a.onbellek_384)),
                  Path(a.veri_kok), kd, "tam")
    y, p = tahmin(model, ds, cihaz, amp, a.eval_batch, a.workers)
    m = R.metrikler(y, p)
    pred_ad = "val_pred.csv" if a.split == "val" else "resmi_val_pred.csv"
    ids, p_kay = val_pred_oku(k.dir / pred_ad)
    sira_ok = ids == [r["image_id"] for r in satirlar]
    uyum = int((p_kay.argmax(1) == m["tahmin"]).sum()) if sira_ok else -1
    p_fark = float(np.abs(p_kay - p).max()) if sira_ok else float("nan")
    hedef = k.metrics.get("val_bacc" if a.split == "val" else "val_bacc_resmi_val")
    cevrilen = [i for i in range(len(y)) if sira_ok and p_kay[i].argmax() != m["tahmin"][i]]
    marj = [float(np.sort(p_kay[i])[-1] - np.sort(p_kay[i])[-2]) for i in cevrilen]
    satir = {"zaman": simdi(), "kaynak_run_id": k.run_id, "varyant": k.varyant, "seed": k.seed, "split": a.split,
             "goruntu": a.goruntu, "cihaz": cihaz_etiketi(cihaz), "amp": amp, "img": k.rc["img"],
             "onbellek_kisa_kenar": k.ob_meta.get("kisa_kenar"), "metadata": k.metadata, "n": len(y),
             "bacc_yeniden": m["bacc"], "bacc_kaynak": hedef, "fark": (m["bacc"] - hedef) if hedef is not None else None,
             "auc_makro_yeniden": m["auc_makro"], "argmax_uyum": uyum, "p_max_abs_fark": p_fark,
             "p_medyan_max_abs_fark": float(np.median(np.abs(p_kay - p).max(1))) if sira_ok else float("nan"),
             "cevrilen_ornekler": ";".join(ids[i] for i in cevrilen),
             "cevrilen_kaynak_marj": ";".join(f"{x:.2e}" for x in marj),
             "p_sha256": hashlib.sha256(np.ascontiguousarray(p, dtype=np.float32).tobytes()).hexdigest()[:16],
             "ckpt_epoch": bilgi["ckpt_epoch"], "ckpt_sha256": sha256(k.ckpt), "sure_sn": round(time.time() - t0, 1)}
    satir["esit_1e6"] = bool(hedef is not None and abs(satir["fark"]) <= 1e-6)
    print(f"[k5-test] DOGRULA {k.run_id} split={a.split} goruntu={a.goruntu} cihaz={cihaz} n={len(y)} "
          f"bacc={m['bacc']:.6f} kaynak={hedef} fark={satir['fark']:+.2e} argmax_uyum={uyum}/{len(y)} "
          f"p_max_abs_fark={p_fark:.2e} sure={satir['sure_sn']}s -> {'ESIT' if satir['esit_1e6'] else 'FARKLI'}")
    return satir


R1_KOLLAR = {"baseline256": "20261201-133702_baseline_s0", "K": "20261203-002821_h05-abl-a-onbellek384-img224_s0",
             "H09-384": "20261203-091024_h09-metadata-fuzyon-384_s0"}
R1_MARJ, R1_EN_COK = 1e-3, 2  # SAPMA-1 madde 2 (yalniz baseline256 s0)


def r1_satir(kol: str, r: dict):
    """k5-protokol SAPMA-1 R1 olcutu tek bir dogrulama satiri icin -> (ok, aciklama).
    K s0 ve H09-384 s0: |dBAcc| <= 1e-6 AYNEN (on-kayit §3 R1). baseline256 s0: argmax farki olan HER ornegin kaynak marji
    (en yuksek iki olasilik farki, val_pred.csv) < 1e-3 ve farkli ornek sayisi <= 2."""
    esit = str(r["esit_1e6"]) == "True"
    if kol != "baseline256":
        return esit, f"|fark| {abs(float(r['fark'])):.1e} {'<=' if esit else '>'} 1e-6"
    n, u = int(r["n"]), int(r["argmax_uyum"])
    marj = [float(x) for x in str(r.get("cevrilen_kaynak_marj") or "").split(";") if x]
    ok = esit or ((n - u) <= R1_EN_COK and len(marj) == n - u and all(m < R1_MARJ for m in marj))
    return ok, (f"farkli {n - u} (<= {R1_EN_COK}); kaynak marjlari {marj or '-'} (< {R1_MARJ}); "
                f"fark {float(r['fark']):+.1e}")


def r1_denetle(yol: Path, goruntuler=("onbellek", "jpeg")):
    """R1 (SAPMA-1): uc kol x goruntu yolu icin YALNIZ belirlenimci GPU satirlari; her kol/yol icin EN SON satir."""
    with open(yol, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val" and "belirlenimci" in r["cihaz"]]
    tum_ok, rapor = True, []
    for kol, rid in R1_KOLLAR.items():
        for g in goruntuler:
            ss = [r for r in rows if r["kaynak_run_id"] == rid and r["goruntu"] == g]
            if not ss:
                tum_ok = False
                rapor.append(f"{kol}/{g}: belirlenimci GPU satiri YOK")
                continue
            ok, ac = r1_satir(kol, ss[-1])
            tum_ok &= ok
            rapor.append(f"{kol}/{g}: {'GECTI' if ok else 'KALDI'} — {ac}")
    return tum_ok, rapor


def csv_ekle(yol: Path, satirlar: list[dict]):
    yol.parent.mkdir(parents=True, exist_ok=True)
    yeni = not yol.exists()
    alanlar = list(satirlar[0].keys())
    with open(yol, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        if yeni:
            w.writeheader()
        for s in satirlar:
            w.writerow(s)


# ───────────────────────── TEST (K5 tek acilis) ─────────────────────────
def test_ifade_denetle(a):
    """Her seyden ONCE (kaynak bile okunmadan): ifade ve on-kayit."""
    if a.kilit_ac != KILIT_IFADESI:
        raise SystemExit(f"KILIT: --split test yalniz '--kilit-ac {KILIT_IFADESI}' ile (sef, K5 tek acilis)")
    if not PROTOKOL.exists():
        raise SystemExit(f"KILIT: on-kayit {PROTOKOL} yok — test protokol yazilmadan acilmaz")


def test_kilidi_denetle(a, k: Kaynak):
    """Test dosyasina dokunmadan ONCE: ifade, protokol, run-dir adi, ikinci acilis."""
    test_ifade_denetle(a)
    if not a.run_dir:
        raise SystemExit("KILIT: --split test kosum.py damgasiyla kosulur: --run-dir {RUN_DIR} zorunlu")
    rd = Path(a.run_dir).resolve()
    m = TEST_RUN_DESEN.match(rd.name)
    if not m or m.group("v") != k.varyant or m.group("s") != k.seed:
        raise SystemExit(f"KILIT: run-dir adi '{rd.name}' != '<id>_{k.varyant}-test_s{k.seed}' "
                         f"(kosum.py --varyant {k.varyant}-test --seed {k.seed})")
    onceki = []
    for d in (WS / "runs").glob(f"*_{k.varyant}-test_s{k.seed}"):
        if d.resolve() == rd:
            continue
        dc, dn = d / "degerlendirme_config.json", d / ".done"
        if dc.exists() and dn.exists() and oj(dn).get("rc") == 0 and oj(dc).get("kaynak_run_id") == k.run_id:
            onceki.append(d.name)
    if onceki and not a.ikinci_acilis_beyan:
        raise SystemExit(f"KILIT: {k.run_id} icin basarili test kosumu zaten var {onceki}; ikinci acilis yalniz "
                         f"--ikinci-acilis-beyan '<gerekce>' ile (makalede beyan zorunlu, D1)")
    return rd, onceki


def test_oku(splits: Path):
    R = R_()
    bek = oj(splits / "isic2018_seed42.json").get("dosyalar", {})
    yol = splits / "test.csv"
    h = sha256(yol)
    if bek.get("test.csv") and h != bek["test.csv"]:
        raise SystemExit(f"HATA: test.csv sha256 {h} != split json {bek['test.csv']}")
    with open(yol, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    for r in satirlar:
        if R.SINIFLAR[int(r["label_idx"])] != r["label"]:
            raise SystemExit(f"HATA: test: label/label_idx tutarsiz: {r['image_id']}")
    return satirlar, h


def _alt_bacc(y, tah, maske):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    y, tah, maske = np.asarray(y), np.asarray(tah), np.asarray(maske, bool)
    if maske.sum() == 0:
        return None, None, 0
    return (float(balanced_accuracy_score(y[maske], tah[maske])), float((y[maske] == tah[maske]).mean()),
            int(maske.sum()))


def test_degerlendir(a, kaynak_ad):
    R = R_()
    test_ifade_denetle(a)
    k = Kaynak(kaynak_ad)
    rd, onceki = test_kilidi_denetle(a, k)  # test dosyasina dokunmadan once
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits = Path(a.splits)
    satirlar, test_sha = test_oku(splits)
    model, tf, cihaz, bilgi = model_kur(k, a.cihaz)
    amp = bool(cihaz.type == "cuda" and a.amp)
    kd = kodlayici_kur(k, splits) if k.metadata else None
    modlar = MASKE_MODLARI if k.metadata else ("tam",)
    M, eksik = {}, {}
    tah_tam = None
    for mod in modlar:
        ds = veri_kur(k, satirlar, tf, "jpeg", None, Path(a.veri_kok), kd, mod)
        y, p = tahmin(model, ds, cihaz, amp, a.eval_batch, a.workers)
        m = R.metrikler(y, p)
        ek = MOD_EK[mod]
        R.tahmin_csv(rd / ("test_pred.csv" if mod == "tam" else f"test_pred{ek}.csv"), satirlar, y, p, m["tahmin"])
        if mod == "tam":
            tah_tam, y_tam = m["tahmin"], y
            M.update({"test_bacc": m["bacc"], "test_auc_makro": m["auc_makro"], "test_acc": m["acc"],
                      "test_f1_makro": m["f1_makro"], "test_nll": m["nll"], "test_ece": m["ece"]})
            for c in R.SINIFLAR:
                M[f"test_recall_{c}"] = m["recall"][c]
                M[f"test_auc_{c}"] = m["auc"][c]
        else:
            M[f"test_bacc{ek}"] = m["bacc"]
            M[f"test_auc_makro{ek}"] = m["auc_makro"]
            M[f"test_recall_MEL{ek}"] = m["recall"]["MEL"]
            M[f"test_recall_DF{ek}"] = m["recall"]["DF"]
        print(f"[k5-test] TEST {k.run_id} mod={mod} bacc={m['bacc']:.4f} auc={m['auc_makro']:.4f}")
    alt = {}
    for c in R.SINIFLAR:
        alt[f"recall_{c}"] = M[f"test_recall_{c}"]
        alt[f"auc_{c}"] = M[f"test_auc_{c}"]
    # RAPOR-BASLA: kaynak (dataset) alt gruplari YALNIZ RAPOR (sutun modele girmez; alan kaymasi 'external' icin)
    for ds_ad in sorted({r.get("dataset", "") or "bos" for r in satirlar}):
        b, acc, n = _alt_bacc(y_tam, tah_tam, [(r.get("dataset", "") or "bos") == ds_ad for r in satirlar])
        if n:
            alt[f"kaynak_{ds_ad}_n"] = n
            alt[f"kaynak_{ds_ad}_acc"] = acc
            alt[f"kaynak_{ds_ad}_bacc"] = b
    # RAPOR-BITIR
    if k.metadata:
        H = h09()
        yas_eksik = [H._yas(r) is None for r in satirlar]
        for ad, mk in (("yas_eksik", yas_eksik), ("yas_var", [not x for x in yas_eksik])):
            b, acc, n = _alt_bacc(y_tam, tah_tam, mk)
            if n:
                alt[f"{ad}_n"], alt[f"{ad}_acc"], alt[f"{ad}_bacc"] = n, acc, b
        eksik = {"n": len(satirlar), "yas_eksik": sum(yas_eksik),
                 "yas_sifir": sum(1 for r in satirlar if H._yas(r) == 0.0),
                 "cinsiyet_eksik": sum(1 for r in satirlar if H._deger(r, "sex") not in H.CINSIYET),
                 "konum_eksik_veya_train_disi": sum(1 for r in satirlar if H._deger(r, "localization") not in kd.konumlar)}
    M.update({"test_n": len(satirlar), "egitim_sure_sn": k.metrics.get("egitim_sure_sn"),
              "degerlendirme_sure_sn": round(time.time() - t0, 1), "param_sayisi": bilgi["param_sayisi"],
              "onbellek_kisa_kenar": k.ob_meta.get("kisa_kenar"), "cihaz": cihaz_etiketi(cihaz) + (" amp" if amp else ""),
              "alt_grup": alt})
    M = {kk: v for kk, v in M.items() if not (isinstance(v, float) and not math.isfinite(v))}
    M["alt_grup"] = {kk: v for kk, v in M["alt_grup"].items() if v is not None and math.isfinite(v)}
    izinli = {"egitim_sure_sn", "degerlendirme_sure_sn", "param_sayisi", "onbellek_kisa_kenar", "cihaz", "alt_grup"}
    for kk in M:
        if not (kk.startswith("test_") or kk in izinli):
            raise SystemExit(f"HATA: test metrics.json'da izinsiz anahtar {kk} (yalniz test_ + ikincil)")
    cfg = {"zaman": simdi(), **k.ozet(), "ckpt": str(k.ckpt.relative_to(WS)) if WS in k.ckpt.parents else str(k.ckpt),
           "ckpt_sha256": sha256(k.ckpt), "ckpt_epoch": bilgi["ckpt_epoch"], "test_csv_sha256": test_sha,
           "goruntu": "jpeg -> onbellek_olustur._isle (boyut_wh kaynaktan, BICUBIC) -> degerlendirme_donusumu",
           "degerlendirme_donusumu": str(tf), "amp": amp, "maske_modlari": list(modlar),
           "metadata_kodlama": (kd.ozet() if kd else None), "test_metadata_eksiklik": eksik or None,
           "onceki_test_kosumlari": onceki, "ikinci_acilis_beyan": a.ikinci_acilis_beyan,
           "betik_sha256": sha256(Path(__file__))}
    R.atomik_json(rd / "degerlendirme_config.json", cfg)
    R.atomik_json(rd / "metrics.json", M)
    print(f"[k5-test] BITTI {k.run_id} -> {rd / 'metrics.json'} test_bacc={M['test_bacc']:.4f}")
    return 0


# ───────────────────────── plan / ckpt listesi ─────────────────────────
def kosum_bul(varyant, seed):
    """runs/*_<varyant>_s<seed>, asama 3, .done rc=0, tam_protokol 1; birden cok ise en sonuncusu (not edilir)."""
    adaylar = []
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}")):
        try:
            c, dn = oj(d / "config.json"), oj(d / ".done")
        except Exception:
            continue
        if c.get("varyant") == varyant and int(c.get("asama", 3)) == 3 and dn.get("rc") == 0 \
                and (dn.get("metrics") or {}).get("tam_protokol") == 1:
            adaylar.append(d)
    return adaylar


def plan(a):
    satirlar = []
    for kol, (v, bir, ik) in KOLLAR.items():
        for s in bir + ik:
            ad = kosum_bul(v, s)
            d = ad[-1] if ad else None
            ck = d / "ckpt" / "best.pt" if d else None
            satirlar.append({"kol": kol, "varyant": v, "seed": s, "rol": "birincil" if s in bir else "ikincil",
                             "kaynak_run_id": d.name if d else "", "aday_sayisi": len(ad),
                             "val_bacc": (oj(d / "metrics.json").get("val_bacc") if d else ""),
                             "ckpt_var": bool(ck and ck.exists()),
                             "ckpt_sha256": sha256(ck) if (ck and ck.exists() and a.sha) else "",
                             "metadata": bool(d and (d / "meta_config.json").exists())})
    for s in satirlar:
        durum = "HAZIR" if s["ckpt_var"] else ("CKPT_YOK" if s["kaynak_run_id"] else "KOSUM_YOK")
        print(f"[plan] {s['kol']:10s} {s['varyant']:32s} s{s['seed']} {s['rol']:8s} {s['kaynak_run_id'] or '-':55s} "
              f"{durum} {s['ckpt_sha256'][:12]}")
    if a.liste_csv:
        p = Path(a.liste_csv)
        p = p if p.is_absolute() else WS / p
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
            w.writeheader()
            w.writerows(satirlar)
        print(f"[plan] -> {p}")
    print("\n# TEST komutlari (YALNIZ sef, kilit acildiktan sonra; sirayla, kosum.py damgasiyla):")
    komutlar = []
    for s in satirlar:
        if s["ckpt_var"]:
            komutlar.append(
                f"python ../SK/kosum.py --kok . --kuyruk {a.kuyruk} --asama 3 --gpu-zorunlu --zaman-siniri-dk 20 "
                f"--varyant {s['varyant']}-test --seed {s['seed']} --ebeveyn {s['kaynak_run_id']} "
                f"--etiket \"K5 test ({s['kol']}, {s['rol']}); dondurulmus val-secimli ckpt\" -- "
                f"python scripts/k5_test_degerlendir.py degerlendir --kaynak {s['kaynak_run_id']} --split test "
                f"--run-dir {{RUN_DIR}} --kilit-ac {KILIT_IFADESI} --cihaz {a.cihaz} --veri-kok {a.veri_kok} "
                f"--workers {a.workers}")
            print(komutlar[-1])
    if a.yaz_sh:
        p = Path(a.yaz_sh)
        p = p if p.is_absolute() else WS / p
        p.write_text("#!/bin/bash\n# k5_test_degerlendir.py plan ciktisi (" + simdi() + "); her satir bir kaynak kosum\n"
                     + "\n".join(komutlar) + "\n", encoding="utf-8")
        print(f"[plan] komut dosyasi -> {p} ({len(komutlar)} satir)")
    return satirlar


# ───────────────────────── ana ─────────────────────────
def arguman(argv=None):
    ortak = argparse.ArgumentParser(add_help=False)
    ortak.add_argument("--splits", default=str(WS / "data" / "splits"))
    ortak.add_argument("--veri-kok", default=str(WS / "data" / "isic2018"))
    ortak.add_argument("--onbellek-256", default=str(WS / "data" / "onbellek_256"))
    ortak.add_argument("--onbellek-384", default=str(WS / "data" / "onbellek_384"))
    ortak.add_argument("--cihaz", choices=["cpu", "cuda"], default="cpu")
    ortak.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="yalniz cuda (egitimle ayni)")
    ortak.add_argument("--eval-batch", type=int, default=128)
    ortak.add_argument("--workers", type=int, default=0)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    d = sp.add_parser("degerlendir", parents=[ortak])
    d.add_argument("--kaynak", nargs="+", required=True, help="kaynak run id(ler) ya da klasor yol(lar)i")
    d.add_argument("--split", choices=["val", "resmi_val", "test"], required=True)
    d.add_argument("--goruntu", choices=["onbellek", "jpeg"], default="onbellek",
                   help="dogrulama goruntu kaynagi (test daima jpeg)")
    d.add_argument("--cikti", default="sonuclar/k5-val-yeniden-uretim.csv", help="dogrulama CSV (eklenir)")
    d.add_argument("--run-dir", default=None, help="TEST: {RUN_DIR} (kosum.py)")
    d.add_argument("--kilit-ac", default=None)
    d.add_argument("--ikinci-acilis-beyan", default=None)
    pl = sp.add_parser("plan", parents=[ortak])
    pl.add_argument("--liste-csv", default=None)
    pl.add_argument("--sha", action=argparse.BooleanOptionalAction, default=True)
    pl.add_argument("--yaz-sh", default=None, help="kosum.py komutlarini bu dosyaya yaz (k5t_baslat.sh)")
    pl.add_argument("--kuyruk", default="k5t", help="kosum.py --kuyruk etiketi (runs_paketle --sadece-kuyruk)")
    r1 = sp.add_parser("r1", help="SAPMA-1 R1 olcutu (belirlenimci GPU dogrulama satirlari); rc 0 = GECTI")
    r1.add_argument("--csv", required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = arguman(argv)
    if a.komut == "r1":
        c = Path(a.csv)
        ok, rapor = r1_denetle(c if c.is_absolute() else WS / c)
        for x in rapor:
            print(f"[R1] {x}")
        print(f"[R1] SONUC: {'GECTI — test acilabilir' if ok else 'KALDI — TEST ACILMAZ'} (k5-protokol §3 R1 / SAPMA-1)")
        return 0 if ok else 1
    if a.komut == "plan":
        test_erisim_kilidi()
        plan(a)
        return 0
    if a.split != "test":
        test_erisim_kilidi()
        if a.run_dir:
            raise SystemExit("HATA: dogrulama modu metrics.json/run-dir YAZMAZ (leaderboard'a satir girmez); --cikti kullan")
        satirlar = [dogrula(a, kk) for kk in a.kaynak]
        c = Path(a.cikti)
        csv_ekle(c if c.is_absolute() else WS / c, satirlar)
        return 0 if all(s["esit_1e6"] for s in satirlar) else 1
    if len(a.kaynak) != 1:
        raise SystemExit("HATA: test modu tek kaynak (kosum basina bir damga)")
    return test_degerlendir(a, a.kaynak[0])


if __name__ == "__main__":
    sys.exit(main())
