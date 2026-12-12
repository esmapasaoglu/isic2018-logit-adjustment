#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur3_birim_kontrol.py — K4 tur 3 kollarinin (H07 cosine lr, H08 yalniz-geometrik RA — ebeveyn H05; A(a) H05 ablasyon (a)
onbellek-kontrol kolu — H01 komutu + onbellek_384) CPU birim kontrolleri + tur3/tur3b kuyruk satirlarinin tek-degisken
denetimi. Egitim YOK (saniyeler). Her kontrol GECTI/KALDI/ATLANDI basar; herhangi KALDI -> rc=1.

  K0  kayitlar: uc kosucu AYNI H05 modul nesnesini (o da AYNI H01'i) kullanir; la_tau1 = H01 fonksiyonu; ARTIRMALAR'da
      geo_randaug_m9; argparse kabul ediyor; yeni dosyalarda KayipLA / cross_entropy / onbellek_denetle / kendi
      zamanlayici kopyasi yok. K0b: rakip_kos.py, onbellek_olustur.py, H01/H05 kos.py tur2 paketindekiyle bit-bit ayni.
  K1  H07 cosine: (a) rakip_kos.py kancasi (CosineLRScheduler(t_initial=a.epoch, warmup_t=a.isinma_epoch, lr_min=0.01 lr),
      step(ep) epoch sonunda) kaynakta aynen; (b) kancanin dongu benzetimi (epoch basi lr) T=20/2/3'te kosucunun formul
      dizisiyle esit ve kart plasebo degerleriyle (ep1 1.000e-04, ep2 9.94e-05, ep10 5.82e-05, ep20 1.61e-06; duman ep2
      5.05e-05; on-ucus 7.53e-05 / 2.58e-05) eslesir; (c) lr_denetle dogru cizelgeyi kabul, sabit lr'yi REDDEDER;
      (d) arguman farki H05'e gore yalniz zamanlayici; tf_egitim / tf_deger dizgeleri H05 ile bit-bit ayni.
  K2  H08 geometrik RA: (a) hat = RRC, HFlip, VFlip, RandAugment, ColorJitter(0.8-1.2 x3), ToTensor, Normalize;
      (b) ebeveyn_hatti (AA=None) == rakip artirma_standart (384; dizge + ayni tohumla tensorler bit-bit);
      (c) RandAugment disindaki ogeler H05 hattiyla ayni; (d) RA islemleri TAM OLARAK GEO, fotometrik (renk) islem YOK,
      n=2, m=9, mstd=0.5, p=0.5, agirliksiz; (e) her islemin hparams/kwargs'i (translate, img_mean, interpolation) timm'in
      kendi "rand-m9-mstd0.5-inc1" RA'sindaki ayni adli islemle ayni (aa_params timm formulu); (f) tf_deger H05 ile ayni;
      (g) ayni seed ayni, farkli seed farkli, ayni seed'de H05'ten farkli (R5); (h) arguman farki yalniz aug;
      (i) la_tau1 pi = H05 s0 kayip_meta (runs yoksa ATLANDI).
  K3  A(a): (a) arguman farki H01'e gore yalniz onbellek (+ --img 224 = varsayilan), H05'e gore yalniz img;
      (b) egitim/degerlendirme dizgeleri H01 (224) ile ayni ve H05 dizgelerinin (384->224) aynisi;
      (c) onbellek korumasi: 256 reddedilir, 384 kabul; (d) onbellek_384 meta = onbellek_256 (split sha256, n, interpolasyon).
  K4  komut tek-degisken: (a) tur3 plani — H07/H08 satirlari tur2 H05 satirlarina (asama 1/3) ve kuyruk-ici
      ebeveyn-h05-onucus koluna (asama 2) gore yalniz kart argumani; A(a) satirlari tur1 H01 satirlarina gore yalniz
      --onbellek(384) + --img 224, H05'e gore yalniz --img; ref kolu = tur2 h05-cozunurluk-384-onucus (arguman, kural,
      zaman); kural ve ebeveyn id'leri; (b) tur3b — H05 s3,s4 = tur2 H05 tam satiri, H01 s3,s4 = tur1 H01 tam satiri,
      yalniz --seed farkli; (c) kuyruk/tur3*.jsonl = plan; (d) ebeveyn kosumlari damgali rc=0 (runs yoksa ATLANDI).
  K5  plasebo korumalari (alt surec): kart argumani olmadan / ikinci degiskenle / yanlis onbellekle kosucular reddeder.
  K6  zaman damgasi: kart/SIRALAMA mtime < tur3(b).beklenti.json mtime < tur3(b).jsonl mtime (zip acilimi mtime'i
      korumazsa ATLANDI — yerel WS kanittir).
  --log-denetim RUN... / --kuyruk-log tur3|tur3b: kart "Ek denetim (log)" maddeleri + metrics.json (val_ var, test_ yok,
      param sayisi, onbellek kisa kenari, img), gecmis.csv lr sutunu (H07 cosine, digerleri sabit), artirma_meta /
      lr_denetim / bellek_meta alanlari.

Okur: data/splits/{train,val}.csv, isic2018_seed42.json, onbellek(ler) (yalniz train/val/resmi_val), kuyruk/tur1.jsonl,
      kuyruk/tur2.jsonl, kuyruk/tur3*.jsonl, runs/<H05 s0>/kayip_meta.json, colab/isic34_ws_paket_tur2.zip (PAKET_ICERIK).
      test.csv OKUNMAZ.
Kullanim (WS kokunden):
  python scripts/tur3_birim_kontrol.py [--onbellek data/onbellek_256 --onbellek-384 data/onbellek_384]
  python scripts/tur3_birim_kontrol.py --log-denetim runs/<kosum> [runs/<kosum> ...]
  python scripts/tur3_birim_kontrol.py --kuyruk-log tur3          # kuyruktaki butun damgali kosumlar (Colab betigi)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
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
import rakip_kos as R  # noqa: E402

SONUC = []
PARAM = 4016515
H05_S0 = "20261202-174254_h05-cozunurluk-384_s0"
DC = {"interpolation": "bicubic", "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
CJ = "ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2), saturation=(0.8, 1.2), hue=None)"
GEO = ["Rotate", "ShearX", "ShearY", "TranslateXRel", "TranslateYRel"]
FOTOMETRIK = ["AutoContrast", "Equalize", "Invert", "Posterize", "Solarize", "Color", "Contrast", "Brightness", "Sharpness"]
COLAB = SimpleNamespace(veri_kok="/content/isic34/data/isic2018", onbellek="/content/isic34/data/onbellek_256",
                        onbellek_384="/content/isic34/data/onbellek_384", python="python", workers=2, plan=None, ad="tur3")
ABL = "h05-abl-a-onbellek384-img224"
# kart plasebo degerleri (H07 yan-etki (1) ve kuyruk beklenti taslagi), 3 anlamli basamak
KART_LR = {20: {1: 1.00e-04, 2: 9.94e-05, 10: 5.82e-05, 20: 1.61e-06}, 2: {1: 1.00e-04, 2: 5.05e-05},
           3: {1: 1.00e-04, 2: 7.53e-05, 3: 2.58e-05}}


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


T2 = modul_yukle("tur2_birim_kontrol_yard", WS / "scripts/tur2_birim_kontrol.py")  # yardimcilar (kopya yok)
tensor_esit, uygula, arg_sozluk, fark, ornek_goruntuler = (T2.tensor_esit, T2.uygula, T2.arg_sozluk, T2.fark,
                                                         T2.ornek_goruntuler)


def taban_ad(v: str) -> str:
    for s in ("-yerel-duman", "-duman", "-onucus"):
        if v.endswith(s):
            return v[: -len(s)]
    return v


def vars_fark(a, b):
    va, vb = vars(a), vars(b)
    return {k: (vb[k], va[k]) for k in va if va[k] != vb.get(k)}


def gecmis_lr(d: Path):
    with open(d / "gecmis.csv", encoding="utf-8", newline="") as f:
        return [float(r["lr"]) for r in csv.DictReader(f)]


# ───────────────────────────── log denetimi ─────────────────────────────
def log_denetim(dirs):
    h07 = modul_yukle("h07_kos", WS / "varyantlar/h07-cosine-lr/kos.py")
    for d in dirs:
        d = Path(d)
        d = d if d.is_absolute() else WS / d
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        v = c["varyant"]
        tb = taban_ad(v)
        log = (d / "stdout.log").read_text(encoding="utf-8", errors="replace") if (d / "stdout.log").exists() else ""
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
        rc = json.loads((d / "rakip_config.json").read_text(encoding="utf-8")) if (d / "rakip_config.json").exists() else {}
        i_e, i_d = log.find("egitim donusumu:"), log.find("degerlendirme donusumu:")
        eg = log[i_e:i_d] if i_e >= 0 and i_d > i_e else ""
        dg = log[i_d:i_d + 800] if i_d >= 0 else ""
        sorun = []
        if not any(k.startswith("val_") for k in m):
            sorun.append("metrics.json'da val_ anahtari yok")
        if any(k.startswith("test") for k in m):
            sorun.append("metrics.json'da test anahtari VAR (M4 ihlali)")
        if m.get("param_sayisi") != PARAM:
            sorun.append(f"param_sayisi {m.get('param_sayisi')} != {PARAM}")
        bek_ob = 256 if tb == "h01-la-kayip" else 384
        bek_img = 224 if tb in (ABL, "h01-la-kayip") else 384
        if m.get("onbellek_kisa_kenar") != bek_ob:
            sorun.append(f"onbellek_kisa_kenar {m.get('onbellek_kisa_kenar')} != {bek_ob}")
        if rc and rc.get("img") != bek_img:
            sorun.append(f"rakip_config img {rc.get('img')} != {bek_img}")
        if "OutOfMemory" in log or "out of memory" in log:
            sorun.append("CUDA OOM izi")
        gerek = [f"RandomResizedCropAndInterpolation(size=({bek_img}, {bek_img})", f"Resize(size=({bek_img}, {bek_img})",
                 f"kisa_kenar={bek_ob} boyut={[512, 384] if bek_ob == 384 else [341, 256]}"]
        for s in gerek:
            if s not in log:
                sorun.append(f"log'da yok: {s}")
        lr = gecmis_lr(d) if (d / "gecmis.csv").exists() else []
        if tb == "h07-cosine-lr":
            ok, ayr = h07.lr_denetle(d / "gecmis.csv", len(lr), float(rc.get("lr", 1e-4))) if lr else (False, {})
            if not ok:
                sorun.append(f"lr sutunu cosine'e uymuyor: {lr}")
            lj = json.loads((d / "lr_denetim.json").read_text(encoding="utf-8")) if (d / "lr_denetim.json").exists() else {}
            if lj.get("durum") != "uyumlu" or "[h07] lr plasebo denetimi: UYUMLU" not in log:
                sorun.append("lr_denetim.json/log 'uyumlu' degil")
            if rc and (rc.get("zamanlayici") != "cosine" or rc.get("isinma_epoch") != 0):
                sorun.append(f"rakip_config zamanlayici={rc.get('zamanlayici')} isinma={rc.get('isinma_epoch')}")
        elif lr and any(abs(x - 1e-4) > 1e-9 for x in lr):
            sorun.append(f"sabit lr bekleniyordu: {lr}")
        if "RandAugment" in dg:
            sorun.append("degerlendirmede RandAugment var")
        if tb == "h08-geometrik-ra":
            i_ra = eg.find("RandAugment(n=2, ops=")
            ops = re.findall(r"AugmentOp\(name=(\w+), p=0\.5, m=9, mstd=0\.5\)", eg)
            if i_ra < 0 or ops != GEO or eg.find(CJ) < i_ra:
                sorun.append(f"egitim donusumunde RandAugment(n=2) islemleri {ops} != {GEO} ya da CJ RA'dan sonra degil")
            am = json.loads((d / "artirma_meta.json").read_text(encoding="utf-8")) if (d / "artirma_meta.json").exists() else {}
            if am.get("randaugment_islemler") != GEO:
                sorun.append(f"artirma_meta islemler {am.get('randaugment_islemler')}")
        elif "RandAugment" in eg:
            sorun.append("egitim donusumunde RandAugment var (bu kolda olmamali)")
        if tb == ABL and "[abl-a] kol:" not in log:
            sorun.append("[abl-a] kol satiri yok")
        if tb in (ABL, "h07-cosine-lr", "h08-geometrik-ra", "h05-cozunurluk-384", "ebeveyn-h05-onucus"):
            bm = json.loads((d / "bellek_meta.json").read_text(encoding="utf-8")) if (d / "bellek_meta.json").exists() else {}
            bek_v = "h05-cozunurluk-384" if tb in ("h05-cozunurluk-384", "ebeveyn-h05-onucus") else tb
            if bm.get("varyant") != bek_v or bm.get("durum") != "bitti":
                sorun.append(f"bellek_meta varyant={bm.get('varyant')} durum={bm.get('durum')} (beklenen {bek_v}/bitti)")
        kontrol(f"LOG {d.name}", not sorun,
                f"varyant={v} val_bacc={m.get('val_bacc')} param={m.get('param_sayisi')} ob={m.get('onbellek_kisa_kenar')} "
                f"img={rc.get('img')} lr={[f'{x:.3e}' for x in lr][:3]}..{[f'{x:.3e}' for x in lr][-1:]} "
                f"egitim_sure_sn={m.get('egitim_sure_sn')}" + (f"; SORUN: {sorun}" if sorun else ""))


# ───────────────────────────── ana ─────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onbellek", default=str(WS / "data/onbellek_256"))
    ap.add_argument("--onbellek-384", default=str(WS / "data/onbellek_384"))
    ap.add_argument("--log-denetim", nargs="+", default=None)
    ap.add_argument("--kuyruk-log", default=None, help="bu kuyruga ait butun damgali kosumlarin log denetimi (orn. tur3)")
    a = ap.parse_args()

    if a.kuyruk_log:
        dirs = []
        for d in sorted((WS / "runs").glob("*/")):
            c = d / "config.json"
            if c.exists() and (d / ".done").exists() and json.loads(c.read_text(encoding="utf-8")).get("kuyruk") == a.kuyruk_log:
                dirs.append(d)
        if not dirs:
            print(f"[tur3-birim] kuyruk '{a.kuyruk_log}' icin damgali kosum yok")
            return 3
        a.log_denetim = (a.log_denetim or []) + [str(d) for d in dirs]
    if a.log_denetim:
        log_denetim(a.log_denetim)
        return _bitir()

    import numpy as np  # noqa: F401
    import torch

    ob256, ob384 = Path(a.onbellek), Path(a.onbellek_384)
    deger_orijinal = R.degerlendirme_donusumu
    standart_orijinal = R.ARTIRMALAR["standart"]
    h07 = modul_yukle("h07_kos", WS / "varyantlar/h07-cosine-lr/kos.py")
    h08 = modul_yukle("h08_kos", WS / "varyantlar/h08-geometrik-ra/kos.py")
    abl = modul_yukle("abl_kos", WS / "varyantlar/h05-abl-a-onbellek384-img224/kos.py")
    h05 = sys.modules["h05_cozunurluk_384_kos"]
    h01 = sys.modules["h01_la_kayip_kos"]

    # K0
    ok = (h07.H05 is h05 and h08.H05 is h05 and abl.H05 is h05 and h05.H01 is h01 and abl.H01 is h01
          and R.KAYIPLAR.get("la_tau1") is h01.kayip_la_tau1 and "geo_randaug_m9" in R.ARTIRMALAR
          and R.degerlendirme_donusumu is deger_orijinal and R.ARTIRMALAR["standart"] is standart_orijinal)
    try:
        n1 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--img", "384", "--aug", "geo_randaug_m9"])
        n2 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--img", "384", "--zamanlayici", "cosine"])
        ok = ok and n1.aug == "geo_randaug_m9" and n2.zamanlayici == "cosine" and n2.isinma_epoch == 0
    except SystemExit:
        ok = False
    yasak = ("class KayipLA", "cross_entropy", "def onbellek_denetle", "from timm.scheduler", "import CosineLRScheduler",
             "rakip_kos.main =", "R.main =", "R.degerlendirme_donusumu =")
    kopya = {p: [s for s in yasak if s in (WS / "varyantlar" / p / "kos.py").read_text(encoding="utf-8")]
             for p in ("h07-cosine-lr", "h08-geometrik-ra", ABL)}
    kopya = {k: v for k, v in kopya.items() if v}
    kontrol("K0 kayit+argparse+kopya yok", ok and not kopya,
            f"H05 modulu ortak={h07.H05 is h08.H05 is abl.H05 is h05}; H01 ortak={h05.H01 is abl.H01 is h01}; "
            f"ARTIRMALAR={sorted(R.ARTIRMALAR)}; deg./standart donusum import sonrasi orijinal="
            f"{R.degerlendirme_donusumu is deger_orijinal and R.ARTIRMALAR['standart'] is standart_orijinal}; "
            f"yasak desen: {kopya or 'yok'}")
    pz = WS / "colab/isic34_ws_paket_tur2.zip"
    if pz.exists():
        with zipfile.ZipFile(pz) as zf:
            ic = {d["yol"]: d["sha256"] for d in json.loads(zf.read("isic34/WS/PAKET_ICERIK.json"))["dosyalar"]}
        dosyalar = ["scripts/rakip_kos.py", "scripts/onbellek_olustur.py", "varyantlar/h01-la-kayip/kos.py",
                    "varyantlar/h05-cozunurluk-384/kos.py"]
        es = {f: hashlib.sha256((WS / f).read_bytes()).hexdigest() == ic.get(f"isic34/WS/{f}") for f in dosyalar}
        kontrol("K0b rakip_kos / onbellek_olustur / H01 / H05 kosuculari degismedi (tur2 paketi sha256)", all(es.values()),
                f"{es}")
    else:
        kontrol("K0b degismezlik (tur2 paketi)", None, f"{pz} yok (Colab)")

    # K1 H07
    src = (WS / "scripts/rakip_kos.py").read_text(encoding="utf-8")
    ok_a = ("CosineLRScheduler(opt, t_initial=a.epoch, warmup_t=a.isinma_epoch, warmup_lr_init=a.lr * 0.01," in src
            and "lr_min=a.lr * 0.01)" in src and "        if zam is not None:\n            zam.step(ep)" in src
            and 'lr_simdi = opt.param_groups[0]["lr"]' in src)
    kontrol("K1a H07 rakip_kos cosine kancasi (kaynak)", ok_a,
            "CosineLRScheduler(t_initial=epoch, warmup_t=isinma_epoch, warmup_lr_init=lr_min=0.01 lr); lr epoch basinda "
            "okunur, step(ep) epoch sonunda")
    from timm.scheduler import CosineLRScheduler
    sorun, ozet = [], {}
    for T in (20, 2, 3):
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.Adam([p], lr=1e-4)
        zam = CosineLRScheduler(opt, t_initial=T, warmup_t=0, warmup_lr_init=1e-4 * 0.01, lr_min=1e-4 * 0.01)
        seq = []
        for ep in range(1, T + 1):
            seq.append(opt.param_groups[0]["lr"])
            zam.step(ep)
        bek = h07.beklenen_lr(T, 1e-4)
        if max(abs(x - y) / y for x, y in zip(seq, bek)) > 1e-9:
            sorun.append(f"T={T} benzetim {seq} != formul {bek}")
        for e, v in KART_LR[T].items():
            if abs(seq[e - 1] - v) > 0.5001 * 10 ** (math.floor(math.log10(v)) - 2):  # kart 3 anlamli basamak (yarim birim)
                sorun.append(f"T={T} ep{e} {seq[e - 1]:.3e} != kart {v:.2e}")
        ozet[T] = [f"{x:.3e}" for x in seq] if T < 20 else {e: f"{seq[e - 1]:.3e}" for e in (1, 2, 10, 20)}
    kontrol("K1b H07 cizelge benzetimi = formul = kart plasebo degerleri", not sorun, f"{ozet}" + (f"; SORUN {sorun}" if sorun else ""))
    with tempfile.TemporaryDirectory() as td:
        gy, gs = Path(td) / "iyi.csv", Path(td) / "sabit.csv"
        for yol, dizi in ((gy, h07.beklenen_lr(20, 1e-4)), (gs, [1e-4] * 20)):
            with open(yol, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "lr"])
                for e, x in enumerate(dizi, 1):
                    w.writerow([e, f"{x:.3e}"])
        ok1, _ = h07.lr_denetle(gy, 20, 1e-4)
        ok2, _ = h07.lr_denetle(gs, 20, 1e-4)
    kontrol("K1c H07 lr plasebo denetimi", ok1 and not ok2, f"cosine gecmisi kabul={ok1}; sabit-lr gecmisi reddedildi={not ok2}")
    h05_cmd = ["--run-dir", "x", "--seed", "0", "--asama", "3", "--epoch", "20", "--onbellek", str(ob384), "--loss", "la_tau1",
               "--img", "384"]
    a05 = R.arguman_ayristir(h05_cmd)
    a07 = R.arguman_ayristir(h05_cmd + ["--zamanlayici", "cosine"])
    a08 = R.arguman_ayristir(h05_cmd + ["--aug", "geo_randaug_m9"])
    d07 = vars_fark(a07, a05)
    e05, g05 = str(R.ARTIRMALAR[a05.aug](a05, DC)), str(deger_orijinal(a05, DC))
    e07, g07 = str(R.ARTIRMALAR[a07.aug](a07, DC)), str(R.degerlendirme_donusumu(a07, DC))
    kontrol("K1d H07 tek fark zamanlayici; tf_egitim/tf_deger = H05", d07 == {"zamanlayici": ("sabit", "cosine")} and e07 == e05
            and g07 == g05, f"arguman farki={d07}; egitim esit={e07 == e05}; degerlendirme esit={g07 == g05}")

    # K2 H08
    ims, kaynak = ornek_goruntuler(ob384 if ob384.exists() else None)
    a08.run_dir = None
    t8 = R.ARTIRMALAR["geo_randaug_m9"](a08, DC)
    std = R.artirma_standart(a05, DC)
    adlar = [type(t).__name__ for t in t8.transforms]
    kontrol("K2a H08 hat sirasi + ColorJitter korundu", adlar == ["RandomResizedCropAndInterpolation", "RandomHorizontalFlip",
            "RandomVerticalFlip", "RandAugment", "ColorJitter", "MaybeToTensor", "Normalize"] and str(t8.transforms[4]) == CJ,
            f"{adlar}; CJ={t8.transforms[4]}")
    eh = h08.ebeveyn_hatti(a08, DC)
    esit_diz = str(eh) == str(std)
    esit_ten = tensor_esit(uygula(eh, ims, 11), uygula(std, ims, 11))
    kontrol("K2b H08 ebeveyn_hatti (AA=None) = rakip artirma_standart (384)", esit_diz and esit_ten,
            f"dizge esit={esit_diz}; ayni tohumla {len(ims)} goruntu ({kaynak}) tensor bit-bit esit={esit_ten}")
    kalan = [str(t) for t in t8.transforms if type(t).__name__ != "RandAugment"]
    kontrol("K2c H08 RandAugment disindaki ogeler H05 hattiyla ayni", kalan == [str(t) for t in std.transforms],
            f"{len(kalan)} oge karsilastirildi")
    ra = t8.transforms[3]
    ops = [o.name for o in ra.ops]
    foto = [o for o in ops if any(o.startswith(f) for f in FOTOMETRIK)]
    ok_d = (ops == GEO and not foto and ra.num_layers == 2 and ra.choice_weights is None
            and all(o.magnitude == 9 and o.magnitude_std == 0.5 and o.prob == 0.5 for o in ra.ops))
    kontrol("K2d H08 islem listesi yalniz geometrik (renk islemi yok)", ok_d,
            f"n={ra.num_layers} m={ra.ops[0].magnitude} mstd={ra.ops[0].magnitude_std} p={ra.ops[0].prob} "
            f"agirlik={ra.choice_weights} islemler={ops}; fotometrik={foto or 'yok'}")
    from timm.data.transforms_factory import transforms_imagenet_train
    tam = transforms_imagenet_train(384, scale=(0.08, 1.0), ratio=(3. / 4., 4. / 3.), hflip=0.5, vflip=0.5, color_jitter=0.2,
                                    force_color_jitter=True, auto_augment="rand-m9-mstd0.5-inc1", interpolation="bicubic",
                                    mean=DC["mean"], std=DC["std"], re_prob=0.0)
    ra_t = [t for t in tam.transforms if type(t).__name__ == "RandAugment"][0]
    ref = {o.name: o for o in ra_t.ops}

    def imza(o):
        return (o.magnitude, o.prob, o.magnitude_std, o.magnitude_max, dict(o.hparams), dict(o.kwargs), o.aug_fn, o.level_fn)
    farkli = [o.name for o in ra.ops if o.name not in ref or imza(o) != imza(ref[o.name])]
    kontrol("K2e H08 islem parametreleri = timm'in kendi rand-m9-mstd0.5-inc1 RA'si (ayni adli islemler)", not farkli,
            f"hparams={ {k: (getattr(v, 'name', v)) for k, v in ra.ops[0].hparams.items()} }; "
            f"kwargs={ {k: getattr(v, 'name', v) for k, v in ra.ops[0].kwargs.items()} }; farkli: {farkli or 'yok'}")
    g08 = str(R.degerlendirme_donusumu(a08, DC))
    kontrol("K2f H08 tf_deger = H05", g08 == g05, "degerlendirme dizgesi bit-bit ayni (yalniz train hatti degisir)")
    x0, x0b, x1, xs = uygula(t8, ims, 0), uygula(t8, ims, 0), uygula(t8, ims, 1), uygula(std, ims, 0)
    ok_g = tensor_esit(x0, x0b) and not tensor_esit(x0, x1) and not tensor_esit(x0, xs)
    kontrol("K2g H08 seed bagliligi + degisiklik etkin (R5)", ok_g,
            f"ayni seed ayni={tensor_esit(x0, x0b)}, s0!=s1={not tensor_esit(x0, x1)}, H08!=H05 (ayni seed)={not tensor_esit(x0, xs)}")
    d08 = {k: v for k, v in vars_fark(a08, a05).items() if k != "run_dir"}  # run_dir yukarida K2 icin None yapildi
    kontrol("K2h H08 tek fark aug", d08 == {"aug": ("standart", "geo_randaug_m9")}, f"arguman farki={d08}")
    with open(WS / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        lab = [int(r["label_idx"]) for r in csv.DictReader(f)]
    say = [lab.count(k) for k in range(len(R.SINIFLAR))]
    mdl = R.KAYIPLAR["la_tau1"](SimpleNamespace(run_dir=None), say)
    lp = {c: float(v) for c, v in zip(R.SINIFLAR, mdl.log_pi)}
    km = WS / "runs" / H05_S0 / "kayip_meta.json"
    if km.exists():
        r_ = json.loads(km.read_text(encoding="utf-8"))
        mxd = max(abs(lp[c] - r_["log_pi"][c]) for c in R.SINIFLAR)
        kontrol("K2i la_tau1 log pi = H05 s0 kayip_meta", mxd < 1e-6 and r_["n_train"] == sum(say),
                f"max |fark| = {mxd:.2e}; n_train {sum(say)} vs {r_['n_train']}")
    else:
        kontrol("K2i la_tau1 log pi = H05 s0 kayip_meta", None, f"{km} yok (Colab); sayimlar={dict(zip(R.SINIFLAR, say))}")

    # K3 A(a)
    h01_cmd = ["--run-dir", "x", "--seed", "0", "--asama", "3", "--epoch", "20", "--onbellek", str(ob256), "--loss", "la_tau1"]
    a01 = R.arguman_ayristir(h01_cmd)
    aab = R.arguman_ayristir([x if x != str(ob256) else str(ob384) for x in h01_cmd] + ["--img", "224"])
    dk1, dk5 = vars_fark(aab, a01), vars_fark(aab, a05)
    kontrol("K3a A(a) tek fark: H01'e gore onbellek, H05'e gore img",
            dk1 == {"onbellek": (str(ob256), str(ob384))} and dk5 == {"img": (384, 224)},
            f"vs H01 {dk1}; vs H05 {dk5}")
    eab, gab = str(R.ARTIRMALAR[aab.aug](aab, DC)), str(deger_orijinal(aab, DC))
    e01, g01 = str(R.ARTIRMALAR[a01.aug](a01, DC)), str(deger_orijinal(a01, DC))
    ok_b = (eab == e01 and gab == g01 and e05.replace("(384, 384)", "(224, 224)") == eab
            and g05.replace("(384, 384)", "(224, 224)") == gab and "size=(224, 224)" in eab and "Resize(size=(224, 224)" in gab)
    kontrol("K3b A(a) egitim/degerlendirme dizgeleri = H01 (224) = H05 (384->224)", ok_b, "girdi boyutu 224")
    red = kabul = None
    try:
        abl.H05.onbellek_denetle(str(ob256))
        red = False
    except SystemExit as e:
        red = "kisa_kenar=256" in str(e)
    if ob384.exists():
        try:
            abl.H05.onbellek_denetle(str(ob384))
            kabul = True
        except SystemExit:
            kabul = False
    kontrol("K3c A(a) onbellek korumasi (384 zorunlu)", red and kabul is not False,
            f"256 reddedildi={red}; 384 kabul={kabul if kabul is not None else 'onbellek_384 yok'}")
    if (ob384 / "onbellek.json").exists() and (ob256 / "onbellek.json").exists():
        m256 = json.loads((ob256 / "onbellek.json").read_text(encoding="utf-8"))
        m384 = json.loads((ob384 / "onbellek.json").read_text(encoding="utf-8"))
        sj = json.loads((WS / "data/splits/isic2018_seed42.json").read_text(encoding="utf-8"))["dosyalar"]
        ok_d = (m384["kisa_kenar"] == 384 and m384["boyut_wh"] == [512, 384] and m384["tamam"]
                and m384["split_sha256"] == m256["split_sha256"] and all(sj.get(k) == v for k, v in m384["split_sha256"].items())
                and m384["n"] == m256["n"] and m384["interpolasyon"] == m256["interpolasyon"])
        kontrol("K3d A(a) onbellek_384 meta = onbellek_256 (split sha256, n, interpolasyon)", ok_d,
                f"384: kisa={m384['kisa_kenar']} boyut={m384['boyut_wh']} n={m384['n']}; split esit={m384['split_sha256'] == m256['split_sha256']}")
    else:
        kontrol("K3d A(a) onbellek_384 meta", None, "onbellek.json yok (Colab'da onbellek_olustur sonrasi kosulur)")

    # K4 komutlar
    tk = modul_yukle("tur3_kuyruk_olustur", WS / "scripts/tur3_kuyruk_olustur.py")
    plan3, plan3b = tk.satirlar(COLAB, "tur3"), tk.satirlar(COLAB, "tur3b")
    oku = lambda p: [json.loads(s) for s in (WS / p).read_text(encoding="utf-8").splitlines() if s.strip()]  # noqa: E731
    t1, t2 = oku("kuyruk/tur1.jsonl"), oku("kuyruk/tur2.jsonl")
    t1h = {(j["asama"], j["seed"]): j for j in t1 if j["varyant"].startswith("h01-la-kayip")}
    t2h = {(j["asama"], j["seed"]): j for j in t2 if j["varyant"].startswith("h05-cozunurluk-384")}
    refk = {j["seed"]: j for j in plan3 if j["varyant"] == tk.REF_AD}
    OB384 = COLAB.onbellek_384
    sorun = []

    def kars(j, ref, bek_ek, bek_deg, bek_betik_ref, etiket):
        bv, dv = arg_sozluk(j["komut"])
        br, dr = arg_sozluk(ref["komut"])
        ek, eksik, degisen = fark(dv, dr)
        if ek != bek_ek or eksik or {k: v[1] for k, v in degisen.items()} != bek_deg or br != bek_betik_ref:
            sorun.append(f"{j['varyant']} s{j['seed']} vs {etiket}: ek={ek} eksik={eksik} degisen={degisen} ref_betik={br}")

    for j in plan3:
        k = (j["asama"], j["seed"])
        if j["varyant"] == tk.REF_AD:
            r2 = t2h[k]
            if arg_sozluk(j["komut"]) != arg_sozluk(r2["komut"]) or j["kural"] != r2["kural"] or \
                    j["zaman_siniri_dk"] != r2["zaman_siniri_dk"]:
                sorun.append(f"{tk.REF_AD} s{j['seed']} != tur2 {r2['varyant']}")
            continue
        tb = taban_ad(j["varyant"])
        h05ref = refk[j["seed"]] if j["asama"] == 2 else t2h[k]
        if tb == "h07-cosine-lr":
            kars(j, h05ref, {"--zamanlayici": "cosine"}, {}, tk.H05_BETIK, "H05")
            eb = tk.EBEVEYN_H05
        elif tb == "h08-geometrik-ra":
            kars(j, h05ref, {"--aug": "geo_randaug_m9"}, {}, tk.H05_BETIK, "H05")
            eb = tk.EBEVEYN_H05
        else:
            kars(j, t1h[k], {"--img": "224"}, {"--onbellek": OB384}, tk.H01_BETIK, "H01 (tur1)")
            kars(j, h05ref, {}, {"--img": "224"}, tk.H05_BETIK, "H05")
            eb = tk.EBEVEYN_H01
        if j["ebeveyn"] != eb[j["asama"]][j["seed"]] or j["kural"] != t1h[k]["kural"] or j["kural"] != h05ref["kural"]:
            sorun.append(f"{j['varyant']} s{j['seed']}: ebeveyn/kural uyusmuyor")
    say_ = {}
    for j in plan3:
        say_[j["varyant"]] = say_.get(j["varyant"], 0) + 1
    sira = [taban_ad(j["varyant"]) for j in plan3 if j["asama"] == 3]
    ok_sira = sira == [ABL] * 3 + ["h07-cosine-lr"] * 3 + ["h08-geometrik-ra"] * 3
    kontrol("K4a tur3: tek fark kartin argumani; A(a) = H01 + onbellek_384 + img 224 = H05 (img 224); ref kolu = tur2 H05",
            not sorun and ok_sira, f"{len(plan3)} satir; kollar={say_}; tam sira A(a)->H07->H08={ok_sira}"
            + (f"; SORUN: {sorun}" if sorun else ""))
    sorun = []
    for j in plan3b:
        ref = t2h[(3, "0")] if j["varyant"] == "h05-cozunurluk-384" else t1h[(3, "0")]
        bv, dv = arg_sozluk(j["komut"])
        br, dr = arg_sozluk(ref["komut"])
        ek, eksik, degisen = fark(dv, dr)
        if bv != br or ek or eksik or degisen != {"--seed": ("0", j["seed"])} or j["kural"] != ref["kural"] or \
                j["zaman_siniri_dk"] != ref["zaman_siniri_dk"] or j["varyant"] != ref["varyant"] or j["seed"] not in ("3", "4"):
            sorun.append(f"{j['varyant']} s{j['seed']}: ek={ek} eksik={eksik} degisen={degisen}")
    kontrol("K4b tur3b: H05/H01 s3,s4 = tur2/tur1 tam satiri, yalniz --seed", not sorun and
            [(j["varyant"], j["seed"]) for j in plan3b] == [("h05-cozunurluk-384", "3"), ("h05-cozunurluk-384", "4"),
                                                           ("h01-la-kayip", "3"), ("h01-la-kayip", "4")],
            f"{[(j['varyant'], j['seed']) for j in plan3b]}" + (f"; SORUN: {sorun}" if sorun else ""))
    for ad, plan in (("tur3", plan3), ("tur3b", plan3b)):
        jp = WS / "kuyruk" / f"{ad}.jsonl"
        if jp.exists():
            kontrol(f"K4c kuyruk/{ad}.jsonl = plan (Colab yollari)", oku(f"kuyruk/{ad}.jsonl") == plan, f"{len(plan)} satir")
        else:
            kontrol(f"K4c kuyruk/{ad}.jsonl = plan", None, "dosya henuz yok")
    ebler = sorted({j["ebeveyn"] for j in plan3 if j["ebeveyn"]})
    if (WS / "runs" / ebler[0]).exists():
        kotu = []
        for e in ebler:
            rd = WS / "runs" / e
            try:
                c = json.loads((rd / "config.json").read_text(encoding="utf-8"))
                dn = json.loads((rd / ".done").read_text(encoding="utf-8"))
                if dn.get("rc") != 0 or not (c["varyant"].startswith("h01-la-kayip") or c["varyant"].startswith("h05-cozunurluk-384")):
                    kotu.append(e)
            except Exception:
                kotu.append(e)
        kontrol("K4d ebeveyn kosumlari damgali rc=0", not kotu, f"{len(ebler)} ebeveyn id" + (f"; SORUN {kotu}" if kotu else ""))
    else:
        kontrol("K4d ebeveyn kosumlari damgali", None, "runs/ ebeveyn kosumlari bu makinede yok (Colab)")

    # K5 plasebo korumalari (alt surec; --veri-kok /yok -> koruma calismazsa da egitim baslamaz)
    def red_mi(betik, ek, beklenen):
        r = subprocess.run([sys.executable, betik, "--veri-kok", str(WS / "YOK_KLASOR"), "--run-dir",
                            str(WS / "runs" / "_birim_kontrol_bos"), "--cihaz", "cpu"] + ek,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(WS))
        cikti = (r.stdout or "") + (r.stderr or "")
        return r.returncode != 0 and beklenen in cikti
    B7, B8, BA = "varyantlar/h07-cosine-lr/kos.py", "varyantlar/h08-geometrik-ra/kos.py", f"varyantlar/{ABL}/kos.py"
    o384, o256 = ["--onbellek", str(ob384)], ["--onbellek", str(ob256)]
    L = ["--loss", "la_tau1"]
    durum = [
        ("h07 --zamanlayici yok", red_mi(B7, L + o384 + ["--img", "384"], "plasebo")),
        ("h07 --isinma-epoch 1", red_mi(B7, L + o384 + ["--img", "384", "--zamanlayici", "cosine", "--isinma-epoch", "1"], "isinma")),
        ("h07 --img yok (H05 denetimi)", red_mi(B7, L + o384 + ["--zamanlayici", "cosine"], "--img 384")),
        ("h07 onbellek_256", red_mi(B7, L + o256 + ["--img", "384", "--zamanlayici", "cosine"], "kisa_kenar=256")),
        ("h08 --aug yok", red_mi(B8, L + o384 + ["--img", "384"], "plasebo")),
        ("h08 --img yok", red_mi(B8, L + o384 + ["--aug", "geo_randaug_m9"], "--img 384")),
        ("h08 + cosine", red_mi(B8, L + o384 + ["--img", "384", "--aug", "geo_randaug_m9", "--zamanlayici", "cosine"],
                                "yalniz artirma")),
        ("h08 onbellek_256", red_mi(B8, L + o256 + ["--img", "384", "--aug", "geo_randaug_m9"], "kisa_kenar=256")),
        ("abl-a --img 384", red_mi(BA, L + o384 + ["--img", "384"], "--img 224")),
        ("abl-a --img yok", red_mi(BA, L + o384, "--img 224")),
        ("abl-a onbellek_256", red_mi(BA, L + o256 + ["--img", "224"], "kisa_kenar=256")),
        ("abl-a + cosine", red_mi(BA, L + o384 + ["--img", "224", "--zamanlayici", "cosine"], "yalniz onbellegi")),
    ]
    bos = WS / "runs" / "_birim_kontrol_bos"
    if bos.exists():
        import shutil
        shutil.rmtree(bos, ignore_errors=True)
    kontrol("K5 plasebo/ikinci-degisken/yanlis-onbellek korumalari", all(d[1] for d in durum),
            "; ".join(f"{d[0]}: {'reddedildi' if d[1] else 'REDDEDILMEDI'}" for d in durum))

    # K6 zaman damgasi
    for ad, kartlar in (("tur3", ["hipotezler/H07.md", "hipotezler/H08.md", "hipotezler/SIRALAMA.md"]),
                        ("tur3b", ["hipotezler/SIRALAMA.md"])):
        bj, jl = WS / "kuyruk" / f"{ad}.beklenti.json", WS / "kuyruk" / f"{ad}.jsonl"
        if not (bj.exists() and jl.exists()):
            kontrol(f"K6 {ad} zaman damgasi", None, "dosya yok")
            continue
        tk_ = max((WS / k).stat().st_mtime for k in kartlar)
        tb_, tj = bj.stat().st_mtime, jl.stat().st_mtime
        if (WS / "PAKET_ICERIK.json").exists() or (abs(tj - tb_) < 2 and abs(tb_ - tk_) < 2):
            kontrol(f"K6 {ad} zaman damgasi", None, "mtime'lar esit (zip acilimi) — kanit yerel WS'de")
            continue
        kontrol(f"K6 {ad} zaman damgasi kart < beklenti < kuyruk", tk_ < tb_ < tj,
                f"kart {tk_:.0f} < beklenti {tb_:.0f} < kuyruk {tj:.0f} (fark {tb_ - tk_:.0f}s / {tj - tb_:.0f}s)")
    return _bitir()


def _bitir():
    kaldi = [s for s, d in SONUC if d == "KALDI"]
    atl = [s for s, d in SONUC if d == "ATLANDI"]
    gecti = sum(1 for _, d in SONUC if d == "GECTI")
    print(f"\n[tur3-birim] {gecti}/{len(SONUC)} GECTI" + (f"; ATLANDI: {atl}" if atl else "") + (f"; KALDI: {kaldi}" if kaldi else ""))
    return 1 if kaldi else 0


if __name__ == "__main__":
    sys.exit(main())
