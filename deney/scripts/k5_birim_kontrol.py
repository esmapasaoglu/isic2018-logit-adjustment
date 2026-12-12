#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_birim_kontrol.py — K5 hazirlik birim kontrolleri (CPU; egitim YOK). Her kontrol GECTI/KALDI/ATLANDI basar; KALDI -> rc=1.
test.csv'nin ICERIGI hicbir kontrolde okunmaz: surec basinda audit kancasi kurulur (k5_test_degerlendir.test_erisim_kilidi);
kilit testleri ayri alt surecte, test.csv'ye 'open' girisimini KAYDEDIP reddeden kancayla kosar.

  K0  degismezlik: rakip_kos.py, onbellek_olustur.py, H01/H05/K kosuculari tur4 paketindekiyle bit-bit ayni; H09 kos.py'de tur4
      paketine gore TEK fark 'cinsiyet_maskeli/konum_maskeli' degerlendirme modu (egitim yolu ayni); yeni dosyalarda kopya yok.
  K1  kuyruk: k5a / k5a-v2 satirlari = plan; H09@K ve ebeveyn-k-onucus satirlari tur4a/tur4b'dekiyle BIREBIR; B384-meta satiri =
      tur4y B384 satiri + kosucu + '--loss ce --img 224' ve ayristirilmis argumanlar B384'le ESIT (run_dir haric); ebeveyn-b384-
      onucus = B384 komutu asama 2; seed kumeleri ebeveynle ayni (M5); ebeveyn kosumlari damgali rc=0; zaman sirasi
      H09.md < k5a.beklenti < k5a.jsonl (ve v2).
  K2  B384-meta TEK FARK: (a) R.KAYIPLAR['ce'] is R.kayip_ce, duz CE (agirlik yok, label smoothing 0, mean); (b) kosucu denetimi
      kuyruk argv'sini kabul eder, sapmalari reddeder (la_tau1 / img 384 / --img yok / lr / zamanlayici / sampler-disi / 256
      onbellek); (c) model: yamalar icinde MetaFuzyon 4 089 987 = B0 4 016 515 + 73 472, disinda B0; (d) veri: 4-kanal ornegin ilk 3
      kanali B384 (R.LezyonVeriOnbellek) ciktisiyla bit-bit ayni (egitim+degerlendirme donusumu, ayni tohum); (e) optimizer: ayni
      R.main yolu -> create_optimizer_v2(adam, 1e-4, wd 0) — tip/hiperparametre esit, fark yalniz dal parametreleri; (f) yerel CPU
      duman rakip_config'i B384 yerel dumaniyla yalniz param_sayisi/yol/zaman alanlarinda farkli, kayip_meta.json YOK (la yok).
  K3  test betigi boru hatti: (a) sonuclar/k5-val-yeniden-uretim*.csv — baseline256 s0, K s0, H09-384 s0 satirlari; GPU (cuda+amp)
      satirlari <=1e-6 ESIT olmali [ON-KAYIT; 2026-12-04 SAPMA-1 ile: R1 yalniz 'cuda:0 belirlenimci' satirlarinda — K s0 /
      H09-384 s0 <=1e-6 aynen, baseline256 s0 farkli ornek <=2 ve her birinin kaynak marji <1e-3; etiketsiz eski GPU satirlari eski
      olcutle RAPOR (K3a-eski, ATLANDI); K3a-s olcut fonksiyonunun sentetik testi]; CPU (fp32) satirlari: fark yalniz kaynakta
      (GPU fp16) esik-ustu olmayan esit-sinir ornekten (argmax uyumu >= n-2, medyan |dp| < 1e-3) — rapor; (b) jpeg yolu = onbellek
      yolu (ayni cihazda p_sha256 ESIT; benchmark'li etiketsiz cuda satirlari haric);
      (c) onbellek_olustur._isle(JPEG) = onbellek satiri bit-bit (256 ve 384; 12 val goruntusu); (d) model_kur tutarlilik
      denetimleri (donusum dizgesi, data_cfg, param, strict ckpt) 3 kolda.
  K4  kilit: (a) --split test, --kilit-ac YOK -> red, test.csv'ye open girisimi 0; (b) ifade var ama run-dir adi '-test_s' degil ->
      red, open 0; (c) dogrulama modunda test.csv acma -> PermissionError; (d) PROVA (kuru): test_degerlendir() test_oku yerine
      val alt kumesiyle (128) gecici klasorde kosar -> metrics.json anahtarlari yalniz test_* + izinli ikincil, val_* YOK;
      test_pred.csv + degerlendirme_config.json (kaynak run id, ckpt sha256) yazildi. (Gercek test dosyasi okunmaz.)
  K5  yasak sutun: B384-meta kosucusunda ve k5 betiklerinde model girdisine kaynak/edinim sutunu yok (Grep; 'dataset' yalniz
      test alt_grup RAPOR blogunda); kodlama satirlarda yalniz age/sex/localization'a erisir (dinamik erisim kaydi).
  K6  test_ anahtarlari: runs/*/metrics.json'da 'test' ile baslayan anahtar yalniz varyant adi '-test' ile bitenlerde.
  --kuyruk-log k5a|k5a-v2 / --log-denetim RUN...: metrics (val_ var, test_ yok, param, onbellek 384, img 224, loss), meta_config.

Kullanim (WS kokunden):  python scripts/k5_birim_kontrol.py [--onbellek-384 P --onbellek-256 P]
                         python scripts/k5_birim_kontrol.py --kuyruk-log k5a
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
SONUC = []
PARAM_K, PARAM_H09 = 4016515, 4089987
UC_KOL = {"baseline256": "20261201-133702_baseline_s0", "K": "20261203-002821_h05-abl-a-onbellek384-img224_s0",
          "H09-384": "20261203-091024_h09-metadata-fuzyon-384_s0"}
YASAK_SUTUN = ["dataset", "dx_type", "diagnosis_confirm_type", "lesion_id", "grup_id"]
DEGISMEZ = ["scripts/rakip_kos.py", "scripts/onbellek_olustur.py", "varyantlar/h01-la-kayip/kos.py",
            "varyantlar/h05-cozunurluk-384/kos.py", "varyantlar/h05-abl-a-onbellek384-img224/kos.py",
            "scripts/tur4_kuyruk_olustur.py"]
B384_YEREL_DUMAN = "20261203-080123_baseline-onbellek384-yerel-duman_s0"


def kontrol(ad, ok, mesaj):
    durum = "ATLANDI" if ok is None else ("GECTI" if ok else "KALDI")
    SONUC.append((ad, durum))
    print(f"[{durum}] {ad}: {mesaj}")


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


T = modul_yukle("k5_test_degerlendir_mod", WS / "scripts" / "k5_test_degerlendir.py")
T.test_erisim_kilidi()  # bu surecte test dosyasi ACILAMAZ
import rakip_kos as R  # noqa: E402


def oj(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def oku_jsonl(p: Path):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]


def argv_vars(komut):
    """[python, betik, args...] -> R.arguman_ayristir varlari ({RUN_DIR} ve run_dir haric)."""
    v = vars(R.arguman_ayristir([x if x != "{RUN_DIR}" else "_" for x in komut[2:]]))
    v.pop("run_dir", None)
    return v


# ───────────────────────────── K0 ─────────────────────────────
def k0():
    z = WS / "colab" / "isic34_ws_paket_tur4.zip"
    if not z.exists():
        kontrol("K0a degismezlik (tur4 paketi)", None, "colab/isic34_ws_paket_tur4.zip yok (Colab)")
    else:
        zf = zipfile.ZipFile(z)
        farkli = [f for f in DEGISMEZ if hashlib.sha256(zf.read(f"isic34/WS/{f}")).hexdigest()
                  != hashlib.sha256((WS / f).read_bytes()).hexdigest()]
        kontrol("K0a rakip_kos / onbellek_olustur / H01 / H05 / K / tur4_kuyruk_olustur tur4 paketiyle bit-bit ayni", not farkli,
                f"farkli: {farkli or 'yok'}")
        eski = zf.read("isic34/WS/varyantlar/h09-metadata-fuzyon/kos.py").decode("utf-8").splitlines()
        yeni = (WS / "varyantlar/h09-metadata-fuzyon/kos.py").read_text(encoding="utf-8").splitlines()
        import difflib
        d = [x for x in difflib.unified_diff(eski, yeni, lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
        beklenen = ['+        elif self.mod in ("cinsiyet_maskeli", "konum_maskeli"):  # K5 (yalniz degerlendirme; yas_maskeli kalibi)',
                    '+            v = kd.maskele(v, self.mod[: -len("_maskeli")])']
        kontrol("K0b H09 kos.py: tur4 paketine gore tek fark iki satirlik degerlendirme modu (egitim yolu ayni)", d == beklenen,
                f"diff = {d}")
    kopya = []
    for f in ["scripts/k5_test_degerlendir.py", "scripts/k5_konum_maskeli.py", "scripts/k5_kuyruk_olustur.py",
              "varyantlar/baseline-onbellek384-meta/kos.py"]:
        s = (WS / f).read_text(encoding="utf-8")
        for desen in (r"^class MetaKodlayici", r"^class MetaVeriOnbellek", r"^def kayip_la_tau1", r"^def meta_fuzyon_sinifi",
                      r"^def onbellek_denetle", r"^def tahmin_et", r"^def metrikler"):
            if re.search(desen, s, re.M):
                kopya.append(f"{f}:{desen}")
    kontrol("K0c yeni dosyalarda kopya/yeniden-tanim yok (modul olarak kullanim)", not kopya, f"{kopya or 'yok'}")


# ───────────────────────────── K1 kuyruk ─────────────────────────────
def k1():
    Q = modul_yukle("k5_kuyruk_olustur_mod", WS / "scripts" / "k5_kuyruk_olustur.py")
    T4 = Q.T4
    colab = SimpleNamespace(veri_kok="/content/isic34/data/isic2018", onbellek_384="/content/isic34/data/onbellek_384",
                            python="python", workers=2, plan=None, ad="k5a")
    for ad in ("k5a", "k5a-v2"):
        p = WS / "kuyruk" / f"{ad}.jsonl"
        ok = p.exists() and oku_jsonl(p) == Q.satirlar(colab, ad)
        kontrol(f"K1a kuyruk/{ad}.jsonl = plan", ok, f"{len(oku_jsonl(p)) if p.exists() else 0} satir")
    k5 = Q.satirlar(colab, "k5a")
    eski = [j for f in ("tur4a", "tur4b", "tur4y") for j in oku_jsonl(WS / "kuyruk" / f"{f}.jsonl")]
    E = {(j["varyant"], j["seed"], j["asama"]): j for j in eski}
    h09 = [j for j in k5 if j["komut"][1] == "varyantlar/h09-metadata-fuzyon/kos.py" or j["varyant"] == "ebeveyn-k-onucus"]
    ayni = [E.get((j["varyant"], j["seed"], j["asama"])) == j for j in h09]
    kontrol("K1b H09@K + ebeveyn-k-onucus satirlari tur4a/tur4b'dekiyle BIREBIR (komut, kural, zaman, ebeveyn)",
            all(ayni) and len(h09) == 8, f"{sum(ayni)}/{len(h09)} birebir")
    b384 = {j["seed"]: j for j in eski if j["varyant"] == "baseline-onbellek384" and j["asama"] == 3}
    bd = [j for j in eski if j["varyant"] == "baseline-onbellek384-duman"][0]
    sorun = []
    for j in k5:
        if not j["varyant"].startswith(Q.B384M):
            continue
        ref = b384.get(j["seed"]) if j["asama"] == 3 else bd if j["asama"] == 1 else None
        if j["asama"] == 2:  # B384 asama-2 karsiligi = ref kolu komutu
            ref = [x for x in k5 if x["varyant"] == Q.REF_B384 and x["seed"] == j["seed"]][0]
        bek_komut = [ref["komut"][0], Q.B384M_BETIK] + ref["komut"][2:] + Q.B384M_ARG
        if j["komut"] != bek_komut:
            sorun.append(f"{j['varyant']}/s{j['seed']}: komut")
        if argv_vars(j["komut"]) != argv_vars(ref["komut"]):
            sorun.append(f"{j['varyant']}/s{j['seed']}: arguman farki "
                         f"{ {k: v for k, v in argv_vars(j['komut']).items() if argv_vars(ref['komut']).get(k) != v} }")
        if j["kural"] != ref["kural"] or j["zaman_siniri_dk"] != ref["zaman_siniri_dk"]:
            sorun.append(f"{j['varyant']}/s{j['seed']}: kural/zaman")
    kontrol("K1c B384-meta = B384 satiri + kosucu + '--loss ce --img 224'; ayristirilmis argumanlar B384 ile ESIT", not sorun,
            f"sorun: {sorun or 'yok'}")
    refb = [j for j in k5 if j["varyant"] == Q.REF_B384]
    okb = all(j["komut"] == T4.komut(colab, T4.RAKIP_BETIK, 2, j["seed"], False, []) and j["asama"] == 2 for j in refb)
    okb = okb and all(argv_vars(j["komut"]) | {"asama": 3, "epoch": 20} == argv_vars(b384["0"]["komut"]) | {"seed": int(j["seed"])}
                      for j in refb)
    kontrol("K1d ebeveyn-b384-onucus = B384 komutu (asama 2, epoch 3; baska fark yok)", okb and len(refb) == 2, f"{len(refb)} satir")
    s3 = lambda v: sorted(j["seed"] for j in k5 if j["varyant"] == v and j["asama"] == 3)  # noqa: E731
    eb_ok = s3(Q.B384M) == ["0", "1", "2"] == s3(T4.H09)
    eb_id = [j["ebeveyn"] for j in k5 if j["ebeveyn"]]
    # 2026-12-03 duzeltme: Colab'da dogrulama-ckpt zip'i ebeveynlerin YALNIZ bir kismini getirir; bu makinede klasoru
    # hic olmayan ebeveyn "eksik" sayilmaz (damga denetimi yerelde 34/0/3 yapildi). Klasoru olup rc!=0 olan KALDI'dir.
    eksik = [e for e in eb_id if (WS / "runs" / e).is_dir() and oj(WS / "runs" / e / ".done").get("rc") != 0]
    yeni_vm = not any((WS / "runs" / e).is_dir() for e in eb_id)  # yeni Colab VM'inde runs/ bos
    kontrol("K1e M5 seed kumeleri ebeveynle ayni (B384 s0-2, K s0-2); ebeveyn kosumlari damgali rc=0",
            (None if eb_ok else False) if yeni_vm else (eb_ok and not eksik),
            f"B384-meta {s3(Q.B384M)}, H09@K {s3(T4.H09)}; damgasiz/eksik ebeveyn {eksik or 'yok'} ({len(eb_id)} id)")
    zs = {n: (WS / n).stat().st_mtime for n in ("hipotezler/H09.md", "kuyruk/k5a.beklenti.json", "kuyruk/k5a.jsonl",
                                                 "kuyruk/k5a-v2.beklenti.json", "kuyruk/k5a-v2.jsonl")}
    sira = zs["hipotezler/H09.md"] < zs["kuyruk/k5a.beklenti.json"] < zs["kuyruk/k5a.jsonl"] and \
        zs["kuyruk/k5a-v2.beklenti.json"] < zs["kuyruk/k5a-v2.jsonl"]
    zip_acilim = abs(zs["kuyruk/k5a.beklenti.json"] - zs["kuyruk/k5a.jsonl"]) < 1e-3
    kontrol("K1f zaman sirasi H09.md < k5a.beklenti < k5a.jsonl (v2 dahil)", None if (zip_acilim and not sira) else sira,
            "zip acilimi (mtime esit) -> yerel kayit gecerli" if zip_acilim and not sira else
            " < ".join(f"{k.split('/')[-1]}" for k in sorted(zs, key=zs.get)))


# ───────────────────────────── K2 B384-meta ─────────────────────────────
def k2(ob384: Path):
    import numpy as np
    import timm
    import torch
    cm_orij = timm.create_model
    BM = modul_yukle("b384_meta_kos", WS / "varyantlar" / "baseline-onbellek384-meta" / "kos.py")
    H = BM.H09
    ce = R.KAYIPLAR.get("ce")(None, [1] * 7)
    ok = R.KAYIPLAR.get("ce") is R.kayip_ce and isinstance(ce, torch.nn.CrossEntropyLoss) and ce.weight is None \
        and ce.label_smoothing == 0.0 and ce.reduction == "mean" and "la_tau1" in R.KAYIPLAR
    kontrol("K2a kayip: R.KAYIPLAR['ce'] is R.kayip_ce -> nn.CrossEntropyLoss(agirlik yok, ls 0, mean) (H01 kaydi 'ce'yi degistirmez)",
            ok, f"ce={ce!r} weight={ce.weight} ls={ce.label_smoothing}")
    taban = ["--veri-kok", "data/isic2018", "--splits", "data/splits", "--run-dir", "_", "--seed", "0", "--asama", "3",
             "--epoch", "20", "--onbellek", str(ob384), "--cihaz", "cuda", "--workers", "2"]
    if not (ob384 / "onbellek.json").exists():
        kontrol("K2b kosucu denetimi", None, f"{ob384} yok")
    else:
        def red(argv):
            try:
                BM.denetle(argv)
                return False
            except SystemExit:
                return True
        kabul = not red(taban + ["--loss", "ce", "--img", "224"])
        sapmalar = {"la_tau1": taban + ["--loss", "la_tau1", "--img", "224"], "img384": taban + ["--loss", "ce", "--img", "384"],
                    "img_yok": taban + ["--loss", "ce"], "loss_yok": taban + ["--img", "224"],
                    "lr": taban + ["--loss", "ce", "--img", "224", "--lr", "3e-4"],
                    "cosine": taban + ["--loss", "ce", "--img", "224", "--zamanlayici", "cosine"],
                    "rrc": taban + ["--loss", "ce", "--img", "224", "--rrc-olcek", "0.255,1.0"],
                    "batch": taban + ["--loss", "ce", "--img", "224", "--batch", "64"]}
        ob256 = WS / "data" / "onbellek_256"
        if (ob256 / "onbellek.json").exists():
            sapmalar["onbellek256"] = [x if x != str(ob384) else str(ob256) for x in taban] + ["--loss", "ce", "--img", "224"]
        r = {k: red(v) for k, v in sapmalar.items()}
        kontrol("K2b kosucu: kuyruk argv'sini kabul eder; ikinci degisken / la_tau1 / 384 / 256 onbellek reddedilir",
                kabul and all(r.values()), f"kabul={kabul}; red={r}")
    with H.yamalar(H.MetaKodlayici(R.split_oku(WS / "data/splits", "train", None))) as dm:
        mm = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=7)
        p_ic = sum(x.numel() for x in mm.parameters())
        ic = type(mm).__name__ == "MetaFuzyon" and R.LezyonVeriOnbellek is H.MetaVeriOnbellek
    b0 = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=7)
    p_dis = sum(x.numel() for x in b0.parameters())
    kontrol("K2c model: yamalar icinde MetaFuzyon (4 089 987 = 4 016 515 + 73 472), cikista B0 (4 016 515) ve orijinal adlar",
            ic and p_ic == PARAM_H09 and p_dis == PARAM_K and timm.create_model is cm_orij
            and R.LezyonVeriOnbellek is H.LezyonVeriOnbellek_ORIJINAL, f"icerde {p_ic}, disarda {p_dis}")
    if (ob384 / "goruntuler_u8.npy").exists():
        a = R.arguman_ayristir(taban + ["--loss", "ce", "--img", "224"])
        dc = {"interpolation": "bicubic", "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
        tf_e, tf_d = R.ARTIRMALAR[a.aug](a, dc), R.degerlendirme_donusumu(a, dc)
        tr = R.split_oku(WS / "data/splits", "train", None)[:8]
        va = R.split_oku(WS / "data/splits", "val", None)[:8]
        H.MetaVeriOnbellek.kodlayici = H.MetaKodlayici(R.split_oku(WS / "data/splits", "train", None))
        es = True
        for sat, tf in ((tr, tf_e), (va, tf_d)):
            d0, d1 = R.LezyonVeriOnbellek(sat, ob384, tf), H.MetaVeriOnbellek(sat, ob384, tf)
            T2 = modul_yukle("tur2_birim_kontrol_yard", WS / "scripts/tur2_birim_kontrol.py")
            T2.tohum(7); x0 = [d0[i][0] for i in range(8)]
            T2.tohum(7); x1 = [d1[i][0] for i in range(8)]
            es = es and all(torch.equal(u[:3], v) for u, v in zip(x1, x0))
        kontrol("K2d veri: B384-meta ornegin ilk 3 kanali B384 (R.LezyonVeriOnbellek) ciktisiyla bit-bit ayni (egitim+deger)",
                es, f"esit={es}; tf_egitim={str(tf_e)[:60]}...")
    else:
        kontrol("K2d veri bit-bit", None, f"{ob384} yok")
    # optimizer: ayni R.main yolu; tip/hiperparametre esit, yalniz parametre kumesi farkli
    from timm.optim import create_optimizer_v2
    a0 = R.arguman_ayristir(["--run-dir", "_"])
    with H.yamalar(H.MetaKodlayici(R.split_oku(WS / "data/splits", "train", None))):
        mm = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=7)
    o0, o1 = (create_optimizer_v2(m, opt=a0.optim, lr=a0.lr, weight_decay=a0.wd) for m in (b0, mm))
    hp = lambda o: [{k: v for k, v in g.items() if k != "params"} for g in o.param_groups]  # noqa: E731
    n0, n1 = (sum(p.numel() for g in o.param_groups for p in g["params"]) for o in (o0, o1))
    kontrol("K2e optimizer: ayni tip ve hiperparametreler (adam, lr 1e-4, wd 0); parametre farki = dal + bas",
            type(o0) is type(o1) and hp(o0) == hp(o1) and n1 - n0 == PARAM_H09 - PARAM_K,
            f"{type(o0).__name__}; grup hp esit={hp(o0) == hp(o1)}; param {n0} -> {n1}")
    yd = sorted((WS / "runs").glob("*_baseline-onbellek384-meta-yerel-duman_s0"))
    if not yd or not (WS / "runs" / B384_YEREL_DUMAN).exists():
        kontrol("K2f yerel CPU duman rakip_config B384 yerel dumaniyla karsilastirma", None, "yerel duman kosumu yok (Colab)")
    else:
        c1, c0 = oj(yd[-1] / "rakip_config.json"), oj(WS / "runs" / B384_YEREL_DUMAN / "rakip_config.json")
        izinli = {"run_dir", "baslangic", "param_sayisi", "torch", "numpy", "python", "platform", "cihaz", "timm", "onbellek_meta",
                  "workers", "cuda", "cudnn"}
        fk = {k: (c0.get(k), c1.get(k)) for k in set(c0) | set(c1) if k not in izinli and c0.get(k) != c1.get(k)}
        ob_es = (c0.get("onbellek_meta") or {}).get("split_sha256") == (c1.get("onbellek_meta") or {}).get("split_sha256") and \
            (c0.get("onbellek_meta") or {}).get("kisa_kenar") == (c1.get("onbellek_meta") or {}).get("kisa_kenar") == 384
        dn = oj(yd[-1] / ".done")
        kontrol("K2f yerel CPU duman: rakip_config B384 yerel dumanindan yalniz param/yol/zaman alanlarinda farkli; loss=ce; "
                "kayip_meta.json YOK; meta_config 18 oznitelik",
                not fk and ob_es and c1.get("param_sayisi") == PARAM_H09 and c1.get("loss") == "ce" and dn.get("rc") == 0
                and not (yd[-1] / "kayip_meta.json").exists() and len(oj(yd[-1] / "meta_config.json").get("oznitelikler", [])) == 18,
                f"{yd[-1].name}: fark {fk or 'yok'}; param {c1.get('param_sayisi')}; rc {dn.get('rc')}; "
                f"egitim_donusumu esit={c0.get('egitim_donusumu') == c1.get('egitim_donusumu')}")


# ───────────────────────────── K3 boru hatti ─────────────────────────────
def k3(ob256: Path, ob384: Path):
    import numpy as np
    satirlar = []
    for f in sorted((WS / "sonuclar").glob("k5-val-yeniden-uretim*.csv")):
        with open(f, encoding="utf-8", newline="") as h:
            satirlar += [dict(r, _dosya=f.name) for r in csv.DictReader(h)]
    for kol, rid in UC_KOL.items():
        ss = [r for r in satirlar if r["kaynak_run_id"] == rid and r["split"] == "val"]
        gpu = [r for r in ss if r["cihaz"].startswith("cuda")]
        cpu = [r for r in ss if r["cihaz"] == "cpu"]
        if not ss:
            kontrol(f"K3a {kol} val yeniden-uretim", None, f"{rid}: satir yok (yerel CPU kosusu / Colab GPU adimi)")
            continue
        # 2026-12-04 SAPMA-1 (k5-protokol sonu; kullanici karari, test ACILMADAN once): R1 artik YALNIZ belirlenimci GPU
        # yolunda (cudnn.deterministic=True, benchmark=False; satirda cihaz='cuda:0 belirlenimci') sayilir.
        #   K s0, H09-384 s0 : |dBAcc| <= 1e-6 AYNEN (eski olcut).
        #   baseline256 s0   : argmax farki olan HER ornegin kaynak marji < 1e-3 ve farkli ornek <= 2 (k5_test_degerlendir.r1_satir).
        # ESKI OLCUT SILINMEDI: etiketsiz (SAPMA-1 oncesi, benchmark yolu) GPU satirlari eski <=1e-6 olcutuyle hesaplanip
        # RAPOR edilir (ATLANDI = karar disi; arsiv). Bu bir esik gevsetmesi degil, kullanici kararli sapmanin uygulanmasidir.
        det = [r for r in gpu if "belirlenimci" in r["cihaz"]]
        eski = [r for r in gpu if "belirlenimci" not in r["cihaz"]]
        if eski:
            ok_eski = all(r["esit_1e6"] == "True" for r in eski)
            kontrol(f"K3a-eski {kol} GPU etiketsiz (SAPMA-1 oncesi) <= 1e-6 [eski olcut, yalniz rapor]", None,
                    f"eski olcut sonucu {'GECERDI' if ok_eski else 'KALIRDI'}: " + "; ".join(
                        f"{r['_dosya']}/{r['goruntu']}: fark {float(r['fark']):+.1e}, uyum {r['argmax_uyum']}/{r['n']}" for r in eski))
        if not det:
            kontrol(f"K3a {kol} R1 (SAPMA-1, belirlenimci GPU)", None,
                    "belirlenimci GPU satiri yok — kanit k5t_baslat.sh adim 8 (test acilmadan once); CPU satirlari asagida (rapor)")
        else:
            sonuc = [(r,) + tuple(T.r1_satir(kol, r)) for r in det]
            kontrol(f"K3a {kol} R1 (SAPMA-1, belirlenimci GPU)", all(x[1] for x in sonuc),
                    "; ".join(f"{r['_dosya']}/{r['goruntu']}: {ac}" for r, ok, ac in sonuc))
        for r in cpu:
            n, u = int(r["n"]), int(r["argmax_uyum"])
            esit = r["esit_1e6"] == "True"
            yakin = u >= n - 2 and float(r["p_medyan_max_abs_fark"]) < 1e-3
            kontrol(f"K3a' {kol} CPU fp32 ({r['goruntu']}) val yeniden-uretim", esit or yakin,
                    f"{float(r['bacc_yeniden']):.6f} vs kaynak {float(r['bacc_kaynak']):.6f} (fark {float(r['fark']):+.2e}); "
                    f"argmax {u}/{n}; medyan|dp| {float(r['p_medyan_max_abs_fark']):.1e}; cevrilen {r['cevrilen_ornekler'] or '-'} "
                    f"(kaynak top1-top2 marji {r['cevrilen_kaynak_marj'] or '-'}) -> {'ESIT' if esit else 'fp16/fp32 esit-sinir farki (rapor)'}")
    def sent(kol, n, u, marj, fark, esit="False"):
        return {"n": str(n), "argmax_uyum": str(u), "cevrilen_kaynak_marj": ";".join(f"{m:.2e}" for m in marj),
                "fark": str(fark), "esit_1e6": esit}
    durumlar = [("baseline256", sent("baseline256", 1504, 1502, [0.0, 0.0], -9.9e-4), True),
                ("baseline256", sent("baseline256", 1504, 1503, [2e-3], -6e-4), False),
                ("baseline256", sent("baseline256", 1504, 1501, [0.0, 0.0, 0.0], -1e-3), False),
                ("baseline256", sent("baseline256", 1504, 1504, [], 0.0, "True"), True),
                ("K", sent("K", 1504, 1503, [1.5e-3], -1.4e-4), False),
                ("K", sent("K", 1504, 1503, [1e-5], -1.4e-4), False),  # K/H09'da marj istisnasi YOK
                ("H09-384", sent("H09-384", 1504, 1504, [], 0.0, "True"), True)]
    gercek = [T.r1_satir(k, r)[0] for k, r, _ in durumlar]
    kontrol("K3a-s R1 (SAPMA-1) olcut fonksiyonu: sentetik 7 durum (baseline marj/sayi siniri; K/H09 istisnasiz)",
            gercek == [b for *_, b in durumlar], f"beklenen {[b for *_, b in durumlar]} / bulunan {gercek}")
    jp = {}
    for r in satirlar:
        # benchmark=True (etiketsiz cuda) satirlari calistirmalar arasi belirlenimsizdir (SAPMA-1 tetigi) -> karar disi
        if r["cihaz"].startswith("cuda") and "belirlenimci" not in r["cihaz"]:
            continue
        jp.setdefault((r["kaynak_run_id"], r["cihaz"], r["split"]), {})[r["goruntu"]] = r["p_sha256"]
    ciftler = {k: v for k, v in jp.items() if "onbellek" in v and "jpeg" in v}
    kontrol("K3b jpeg yolu (test yolu) = onbellek yolu: ayni cihazda olasilik sha256'si ESIT",
            (all(v["onbellek"] == v["jpeg"] for v in ciftler.values()) if ciftler else None),
            "; ".join(f"{k[0][:30]}@{k[1]}: {v['onbellek']} {'==' if v['onbellek'] == v['jpeg'] else '!='} {v['jpeg']}"
                      for k, v in ciftler.items()) or "cift yok")
    va = R.split_oku(WS / "data/splits", "val", None)[:12]
    veri = WS / "data" / "isic2018"
    for ob in (ob256, ob384):
        if not (ob / "goruntuler_u8.npy").exists() or not (veri / va[0]["yol"]).exists():
            kontrol(f"K3c _isle(JPEG) = onbellek satiri ({ob.name})", None, "onbellek ya da JPEG yok")
            continue
        m = oj(ob / "onbellek.json")
        with open(ob / "indeks.csv", encoding="utf-8", newline="") as f:
            idx = {r["image_id"]: int(r["satir"]) for r in csv.DictReader(f)}
        arr = np.load(ob / "goruntuler_u8.npy", mmap_mode="r")
        W, Hh = m["boyut_wh"]
        es = all(np.array_equal(T.ob()._isle((str(veri / r["yol"]), W, Hh)), np.array(arr[idx[r["image_id"]]])) for r in va)
        kontrol(f"K3c onbellek_olustur._isle(JPEG, {W}x{Hh}) = {ob.name} satiri bit-bit (12 val)", es, f"esit={es}")
    for kol, rid in UC_KOL.items():
        if not (WS / "runs" / rid / "ckpt" / "best.pt").exists():
            kontrol(f"K3d {kol} model_kur denetimleri", None, "kaynak/ckpt bu makinede yok")
            continue
        k = T.Kaynak(rid)
        if not k.ckpt.exists():
            kontrol(f"K3d {kol} model_kur denetimleri", None, "ckpt yok")
            continue
        try:
            _, tf, _, b = T.model_kur(k, "cpu")
            kontrol(f"K3d {kol} model_kur: strict ckpt, param, data_cfg, degerlendirme donusumu dizgesi kaynakla ayni", True,
                    f"param {b['param_sayisi']}, ckpt epoch {b['ckpt_epoch']}, img {k.rc['img']}, metadata {k.metadata}")
        except SystemExit as e:
            kontrol(f"K3d {kol} model_kur", False, str(e))


# ───────────────────────────── K4 kilit ─────────────────────────────
KANCA = r"""
import os, sys, runpy
ACILAN = []
def kanca(olay, arg):
    if olay == "open" and arg and isinstance(arg[0], (str, bytes, os.PathLike)):
        s = os.fsdecode(arg[0])
        if "test.csv" in s or "Task3_Test_" in s:
            ACILAN.append(s)
            sys.stderr.write("TEST_OPEN_GIRISIMI " + s + "\n")
            raise PermissionError("birim-kontrol kancasi: test dosyasi")
sys.addaudithook(kanca)
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    sys.stderr.write("ACILAN_SAYISI %d\n" % len(ACILAN))
"""


def alt_surec(args):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(KANCA)
    try:
        r = subprocess.run([sys.executable, f.name, str(WS / "scripts" / "k5_test_degerlendir.py")] + args,
                           capture_output=True, text=True, encoding="utf-8", cwd=str(WS),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    finally:
        os.unlink(f.name)
    out = r.stdout + r.stderr
    m = re.search(r"ACILAN_SAYISI (\d+)", out)
    return r.returncode, out, int(m.group(1)) if m else -1


def k4():
    src = UC_KOL["baseline256"]
    tmp = Path(tempfile.mkdtemp(prefix="k5birim_"))
    rc, out, n = alt_surec(["degerlendir", "--kaynak", src, "--split", "test", "--run-dir",
                            str(tmp / "20261203-000000_baseline-test_s0")])
    kontrol("K4a --split test, --kilit-ac YOK -> red; test dosyasina open girisimi 0", rc != 0 and "KILIT" in out and n == 0,
            f"rc={rc}; open={n}; {[l for l in out.splitlines() if 'KILIT' in l][:1]}")
    rc, out, n = alt_surec(["degerlendir", "--kaynak", src, "--split", "test", "--kilit-ac", T.KILIT_IFADESI, "--run-dir",
                            str(tmp / "20261203-000000_baseline_s0")])
    neden = "protokol yok" if not T.PROTOKOL.exists() else "run-dir adi"
    yok = not (WS / "runs" / src).exists() and T.PROTOKOL.exists()
    kontrol(f"K4b ifade var ama {neden} -> red; open girisimi 0",
            None if yok else (rc != 0 and "KILIT" in out and n == 0),
            f"rc={rc}; open={n}; {[l for l in out.splitlines() if 'KILIT' in l][:1]}")
    try:
        open(WS / "data" / "splits" / "test.csv", "rb").close()
        engel = False
    except PermissionError:
        engel = True
    kontrol("K4c dogrulama modlarinda (bu surec) test.csv acma -> PermissionError (audit kancasi)", engel, f"engellendi={engel}")
    # K4d PROVA: test_degerlendir()'in yazma yolu, test_oku yerine val alt kumesiyle (gercek test okunmaz)
    if not (WS / "runs" / src / "ckpt" / "best.pt").exists():
        kontrol("K4d PROVA test yazma yolu", None, f"kaynak {src} ckpt bu makinede yok (yeni VM)")
        return
    k = T.Kaynak(src)
    if not k.ckpt.exists() or not (WS / "data/isic2018" / R.split_oku(WS / "data/splits", "val", None)[0]["yol"]).exists():
        kontrol("K4d PROVA test yazma yolu", None, "ckpt ya da val JPEG yok")
        return
    va = R.tabakali_alt_kume(R.split_oku(WS / "data/splits", "val", None), 128)
    rd = tmp / f"20261203-000000_{k.varyant}-test_s{k.seed}"
    orij_oku, orij_prot = T.test_oku, T.PROTOKOL
    T.test_oku = lambda splits: (va, "PROVA-val-alt-kume")
    if not T.PROTOKOL.exists():
        T.PROTOKOL = Path(__file__)  # yalniz PROVA (protokol kosulu ayrica K4b'de)
    try:
        a = SimpleNamespace(kilit_ac=T.KILIT_IFADESI, run_dir=str(rd), ikinci_acilis_beyan=None, splits=str(WS / "data/splits"),
                            veri_kok=str(WS / "data/isic2018"), cihaz="cpu", amp=True, eval_batch=64, workers=0)
        T.test_degerlendir(a, src)
    finally:
        T.test_oku, T.PROTOKOL = orij_oku, orij_prot
    m, c = oj(rd / "metrics.json"), oj(rd / "degerlendirme_config.json")
    izinli = {"egitim_sure_sn", "degerlendirme_sure_sn", "param_sayisi", "onbellek_kisa_kenar", "cihaz", "alt_grup"}
    temiz = all(x.startswith("test_") or x in izinli for x in m) and not any(x.startswith("val") for x in m)
    ok = temiz and "test_bacc" in m and (rd / "test_pred.csv").exists() and c.get("kaynak_run_id") == src \
        and c.get("ckpt_sha256") == T.sha256(k.ckpt) and m.get("test_n") == len(va)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    kontrol("K4d PROVA (val alt kumesi 128, gecici klasor): metrics yalniz test_* + izinli, val_* yok; test_pred.csv + "
            "degerlendirme_config (kaynak id, ckpt sha256)", ok,
            f"anahtar {len(m)}; test_bacc(PROVA, val-128)={m.get('test_bacc')}; ckpt_sha={str(c.get('ckpt_sha256'))[:12]}; "
            f"gecici dizin silindi")


# ───────────────────────────── K5 / K6 ─────────────────────────────
def k5():
    sorun = []
    for f in ["varyantlar/baseline-onbellek384-meta/kos.py", "scripts/k5_konum_maskeli.py", "scripts/k5_kuyruk_olustur.py"]:
        s = (WS / f).read_text(encoding="utf-8")
        sorun += [f"{f}:{y}" for y in YASAK_SUTUN if re.search(rf"[\"']{y}[\"']", s)]
    s = (WS / "scripts/k5_test_degerlendir.py").read_text(encoding="utf-8").splitlines()
    rapor = False
    for i, l in enumerate(s):
        rapor = (rapor or "# RAPOR-BASLA" in l) and "# RAPOR-BITIR" not in l
        for y in YASAK_SUTUN:
            if re.search(rf"[\"']{y}[\"']", l) and not rapor:
                sorun.append(f"k5_test_degerlendir.py:{i + 1}:{y}")
    H = modul_yukle("h09_metadata_fuzyon_kos", WS / "varyantlar/h09-metadata-fuzyon/kos.py")
    erisim = set()

    class Kayit(dict):
        def get(self, k, *a):
            erisim.add(k)
            return super().get(k, *a)

        def __getitem__(self, k):
            erisim.add(k)
            return super().__getitem__(k)
    tr = R.split_oku(WS / "data/splits", "train", None)
    kd = H.MetaKodlayici([Kayit(r) for r in tr])
    for r in R.split_oku(WS / "data/splits", "val", None)[:200]:
        kd.kodla(Kayit(r))
    kontrol("K5 yasak sutun: k5 kodunda model girdisine kaynak/edinim sutunu yok ('dataset' yalniz test RAPOR alt_grup'u); "
            "kodlama yalniz age/sex/localization'a erisir", not sorun and erisim == {"age", "sex", "localization"},
            f"sorun {sorun or 'yok'}; dinamik erisim {sorted(erisim)}")


def k6():
    kotu, n = [], 0
    for mf in (WS / "runs").glob("*/metrics.json"):
        m = oj(mf)
        if any(k.lower().startswith("test") for k in m):
            n += 1
            v = oj(mf.parent / "config.json").get("varyant", "")
            if not v.endswith("-test"):
                kotu.append(mf.parent.name)
    kontrol("K6 test_ anahtarlari yalniz '-test' varyantlarinda (M4 / sozlesme satir 100)", not kotu,
            f"test anahtarli metrics {n}; ihlal {kotu or 'yok'}")


# ───────────────────────────── log denetimi ─────────────────────────────
def log_denetim(dirs):
    for d in dirs:
        d = Path(d) if Path(d).is_absolute() else WS / d
        c, m, rc = oj(d / "config.json"), oj(d / "metrics.json"), oj(d / "rakip_config.json")
        v = c.get("varyant", d.name)
        sorun = []
        if "val_bacc" not in m:
            sorun.append("val_bacc yok")
        if any(k.lower().startswith("test") for k in m):
            sorun.append("test anahtari VAR (M4)")
        if m.get("onbellek_kisa_kenar") != 384 or rc.get("img") != 224:
            sorun.append(f"onbellek {m.get('onbellek_kisa_kenar')} img {rc.get('img')}")
        meta = v.startswith("baseline-onbellek384-meta") or v.startswith("h09-metadata-fuzyon")
        if meta:
            mc = oj(d / "meta_config.json")
            if m.get("param_sayisi") != PARAM_H09 or len(mc.get("oznitelikler", [])) != 18 \
                    or mc.get("okunan_sutunlar") != ["age", "sex", "localization"]:
                sorun.append(f"meta: param {m.get('param_sayisi')} oz {len(mc.get('oznitelikler', []))}")
            if (mc.get("ilk_egitim_batch") or {}).get("metadata_sifirdan_farkli_satir_orani", 0) <= 0:
                sorun.append("ilk batch metadata sifir")
        elif m.get("param_sayisi") != PARAM_K:
            sorun.append(f"param {m.get('param_sayisi')}")
        bek_loss = "ce" if (v.startswith("baseline-onbellek384") or v == "ebeveyn-b384-onucus") else "la_tau1"
        if rc.get("loss") != bek_loss:
            sorun.append(f"loss {rc.get('loss')} != {bek_loss}")
        kontrol(f"LOG {d.name}", not sorun, f"{v}: val_bacc={m.get('val_bacc')} sorun={sorun or 'yok'}")


def _bitir():
    k = sum(1 for _, s in SONUC if s == "KALDI")
    g = sum(1 for _, s in SONUC if s == "GECTI")
    at = sum(1 for _, s in SONUC if s == "ATLANDI")
    print(f"[k5-birim] GECTI {g} / KALDI {k} / ATLANDI {at} (toplam {len(SONUC)})")
    return 1 if k else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onbellek-384", default=str(WS / "data" / "onbellek_384"))
    p.add_argument("--onbellek-256", default=str(WS / "data" / "onbellek_256"))
    p.add_argument("--kuyruk-log", default=None)
    p.add_argument("--log-denetim", nargs="*", default=None)
    a = p.parse_args()
    if a.kuyruk_log or a.log_denetim:
        dirs = list(a.log_denetim or [])
        if a.kuyruk_log:
            dirs += [d for d in sorted((WS / "runs").glob("*/")) if oj(d / "config.json").get("kuyruk") == a.kuyruk_log
                     and (d / ".done").exists()]
        log_denetim(dirs)
        return _bitir()
    ob384, ob256 = Path(a.onbellek_384), Path(a.onbellek_256)
    for f in (k0, k1, lambda: k2(ob384), lambda: k3(ob256, ob384), k4, k5, k6):
        try:
            f()
        except Exception as e:  # bir bolumun cokmesi KALDI sayilir
            import traceback
            traceback.print_exc()
            kontrol(f"BOLUM {getattr(f, '__name__', 'lambda')}", False, f"{type(e).__name__}: {e}")
    return _bitir()


if __name__ == "__main__":
    sys.exit(main())
