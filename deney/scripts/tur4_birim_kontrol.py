#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur4_birim_kontrol.py — K4 tur 4 kollarinin (ebeveyn K = h05-abl-a-onbellek384-img224: H09 metadata fuzyonu, H10 RRC alt
olcegi 0.255, H08b geometrik RA 224; adalet kolu baseline-onbellek384; yedek H09-384) CPU birim kontrolleri + tur4 kuyruk
planlarinin tek-degisken denetimi. Egitim YOK (saniyeler-dakika). Her kontrol GECTI/KALDI/ATLANDI basar; KALDI -> rc=1.

  K0  kayitlar: uc kosucu AYNI K modulunu (o da AYNI H05/H01'i) kullanir; la_tau1 = H01 fonksiyonu; geo_randaug_m9 = H08
      fonksiyonu; import sonrasi R.LezyonVeriOnbellek / timm.create_model / R.ARTIRMALAR['standart'] / degerlendirme ORIJINAL;
      yeni dosyalarda kopya/yeniden-tanim deseni yok. K0b: rakip_kos.py, onbellek_olustur.py, H01/H05/K/H08 kosuculari tur3
      paketindekiyle bit-bit ayni (degismezlik).
  K1  H09: (a) 18 oznitelik = [yas_z, yas_eksik, sex_male, sex_female, loc_<train'in 'unknown' disi 14 konumu>]; yas ort./std
      ve sozluk yalniz train.csv'den (bagimsiz yeniden hesap); (b) YASAKLI SUTUNLAR: kodlama/sozluk kurulumu satirlarda yalniz
      age/sex/localization'a erisir (dinamik erisim kaydi) + kaynakta yasakli sutun adi dizgesi yok (Grep: h09 kos.py,
      tur4_metadata_tek.py); (c) val metadata'si image_id -> val.csv satiri (rastgele 20 ornek, bagimsiz CSV okumasi), val/train
      image_id kesismesi yok, val yas-eksik orani <= %2, resmi_val tum-eksik; (d) 4-kanalli tensorun ilk 3 kanali K'nin
      tf_egitim / tf_deger ciktisiyla bit-bit ayni (ayni tohum), kanal 3 yalniz [0, :18]'de dolu; (e) maske orani train'de
      ~0.1/grup, val'de 0; (f) ayni seed ayni maske dizisi, farkli seed farkli; (g) param_sayisi = K + dal + bas farki
      (analitik; 4 089 987); (h) resolve_data_config(MetaFuzyon) = B0; ileri gecis (4 kanal -> 7 logit), tum-maskeli cikti
      farkli; (i) yamalar() baglami icerde etkin, cikista geri alinir; (j) BN1d tek-ornekli son batch riski yok (n % 32 != 1).
  K2  H10: (a) arguman farki K'ye gore yalniz rrc_olcek; tf_egitim dizgesi K'den YALNIZ scale=(0.255, 1.0) alaninda farkli;
      tf_deger bit-bit ayni; (b) ayni seed ayni, K'den farkli (degisiklik etkin).
  K3  H08b: (a) hat = RRC(224), HFlip, VFlip, RandAugment, ColorJitter(0.8-1.2 x3), ToTensor, Normalize; (b) RA islemleri TAM
      OLARAK GEO, n=2, m=9, mstd=0.5, p=0.5; translate_const = 100; (c) RA disindaki ogeler K hattiyla ayni; (d) tf_deger = K;
      (e) seed bagliligi + degisiklik etkin; (f) arguman farki yalniz aug; (g) CPU sure orani 224^2 / 384^2 (yalniz bilgi).
  K4  komut tek-degisken: tur4a / tur4a-v2 / tur4b / tur4b-h09 / tur4b-h10 / tur4c(tum kollar) / tur4y / tur4y-b / tur4yc
      planlari — K s3,s4 = tur3 K tam satiri (yalniz --seed); ebeveyn-k-onucus = tur3 K on-ucus satiri aynen; H09 = K satiri
      (yalniz kosucu); H10 = K + --rrc-olcek 0.255,1.0; H08b = K + --aug geo_randaug_m9; B384 = k3-baseline satiri (yalniz
      --onbellek 384); yedek: ebeveyn-h05-onucus = tur3 ref satiri, H09-384 = tur2 H05 satiri (yalniz kosucu); kural/zaman/
      ebeveyn id'leri; kart tam asamasi seed kumesi = ebeveyn (M5); kuyruk/tur4*.jsonl = plan; ebeveyn kosumlari damgali rc=0.
  K5  plasebo / ikinci-degisken / yanlis-onbellek korumalari (alt surec): kart argumani olmadan / ikinci degiskenle /
      256 onbellekle kosucular reddeder.
  K6  zaman damgasi: kart/SIRALAMA mtime < tur4*.beklenti.json mtime < tur4*.jsonl mtime (zip acilimi -> ATLANDI).
  --log-denetim RUN... / --kuyruk-log tur4a|...: kart "Ek denetim" maddeleri + metrics.json (val_ var, test_ yok, param,
      onbellek, img, lr sabit) + kol-ozel log/yan dosyalar (meta_config, metadata_degerlendirme, artirma_meta, bellek_meta).

Okur: data/splits/{train,val,resmi_val}.csv, isic2018_seed42.json, onbellek_384 (+256 varsa), kuyruk/{k3-baseline,tur2,tur3,
      tur4*}.jsonl, runs/<ebeveyn>/.done, colab/isic34_ws_paket_tur3.zip (PAKET_ICERIK). test.csv OKUNMAZ.
Kullanim (WS kokunden):
  python scripts/tur4_birim_kontrol.py [--onbellek-384 data/onbellek_384 --onbellek data/onbellek_256]
  python scripts/tur4_birim_kontrol.py --log-denetim runs/<kosum> [...]
  python scripts/tur4_birim_kontrol.py --kuyruk-log tur4a
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import re
import subprocess
import sys
import time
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
PARAM_K = 4016515
PARAM_H09 = 4089987
DC = {"interpolation": "bicubic", "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
CJ = "ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2), saturation=(0.8, 1.2), hue=None)"
GEO = ["Rotate", "ShearX", "ShearY", "TranslateXRel", "TranslateYRel"]
YASAK_SUTUN = ["dataset", "dx_type", "diagnosis_confirm_type", "lesion_id", "grup_id"]
KONUM_14 = 14
COLAB = SimpleNamespace(veri_kok="/content/isic34/data/isic2018", onbellek_384="/content/isic34/data/onbellek_384",
                        python="python", workers=2, plan=None, ad="tur4a", kollar=None)
K_AD = "h05-abl-a-onbellek384-img224"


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
tensor_esit, uygula, arg_sozluk, fark, ornek_goruntuler, tohum = (T2.tensor_esit, T2.uygula, T2.arg_sozluk, T2.fark,
                                                                 T2.ornek_goruntuler, T2.tohum)


def taban_ad(v: str) -> str:
    if v in ("ebeveyn-k-onucus", "ebeveyn-h05-onucus"):  # referans kollari: ad korunur
        return v
    for s in ("-yerel-duman", "-duman", "-onucus"):
        if v.endswith(s):
            return v[: -len(s)]
    return v


def vars_fark(a, b):
    va, vb = vars(a), vars(b)
    return {k: (vb[k], va[k]) for k in va if va[k] != vb.get(k)}


def oku_jsonl(p: Path):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]


def oj(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ───────────────────────────── log denetimi ─────────────────────────────
def log_denetim(dirs):
    for d in dirs:
        d = Path(d)
        d = d if d.is_absolute() else WS / d
        c = oj(d / "config.json")
        v = c.get("varyant", d.name)
        tb = taban_ad(v)
        log = (d / "stdout.log").read_text(encoding="utf-8", errors="replace") if (d / "stdout.log").exists() else ""
        m = oj(d / "metrics.json")
        rc = oj(d / "rakip_config.json")
        i_e, i_d = log.find("egitim donusumu:"), log.find("degerlendirme donusumu:")
        eg = log[i_e:i_d] if i_e >= 0 and i_d > i_e else ""
        dg = log[i_d:i_d + 800] if i_d >= 0 else ""
        sorun = []
        if not any(k.startswith("val_") for k in m):
            sorun.append("metrics.json'da val_ anahtari yok")
        if any(k.startswith("test") for k in m):
            sorun.append("metrics.json'da test anahtari VAR (M4 ihlali)")
        h09 = tb in ("h09-metadata-fuzyon", "h09-metadata-fuzyon-384")
        bek_param = PARAM_H09 if h09 else PARAM_K
        if m.get("param_sayisi") != bek_param:
            sorun.append(f"param_sayisi {m.get('param_sayisi')} != {bek_param}")
        bek_img = 384 if tb in ("h09-metadata-fuzyon-384", "ebeveyn-h05-onucus", "h05-cozunurluk-384") else 224
        if m.get("onbellek_kisa_kenar") != 384:
            sorun.append(f"onbellek_kisa_kenar {m.get('onbellek_kisa_kenar')} != 384")
        if rc and rc.get("img") != bek_img:
            sorun.append(f"rakip_config img {rc.get('img')} != {bek_img}")
        if "OutOfMemory" in log or "out of memory" in log:
            sorun.append("CUDA OOM izi")
        for s in (f"RandomResizedCropAndInterpolation(size=({bek_img}, {bek_img})", f"Resize(size=({bek_img}, {bek_img})",
                  "kisa_kenar=384 boyut=[512, 384]"):
            if s not in log:
                sorun.append(f"log'da yok: {s}")
        if (d / "gecmis.csv").exists():
            with open(d / "gecmis.csv", encoding="utf-8", newline="") as f:
                lr = [float(r["lr"]) for r in csv.DictReader(f)]
            if any(abs(x - 1e-4) > 1e-9 for x in lr):
                sorun.append(f"sabit lr bekleniyordu: {lr}")
        if "RandAugment" in dg:
            sorun.append("degerlendirmede RandAugment var")
        bek_scale = "scale=(0.255, 1.0)" if tb == "h10-rrc-olcek-0255" else "scale=(0.08, 1.0)"
        if bek_scale not in eg:
            sorun.append(f"egitim donusumunde {bek_scale} yok")
        if tb == "h10-rrc-olcek-0255" and ("[h10] RRC alt olcegi denetimi GECTI" not in log or rc.get("rrc_olcek") != "0.255,1.0"):
            sorun.append(f"h10 rrc denetim satiri / rakip_config rrc_olcek={rc.get('rrc_olcek')}")
        if tb == "h08b-geometrik-ra-224":
            i_ra = eg.find("RandAugment(n=2, ops=")
            ops = re.findall(r"AugmentOp\(name=(\w+), p=0\.5, m=9, mstd=0\.5\)", eg)
            if i_ra < 0 or ops != GEO or eg.find(CJ) < i_ra:
                sorun.append(f"egitim donusumunde RandAugment(n=2) islemleri {ops} != {GEO} ya da CJ RA'dan sonra degil")
            am = oj(d / "artirma_meta.json")
            if am.get("randaugment_islemler") != GEO or am.get("varyant") != "h08b-geometrik-ra-224" or \
                    (am.get("aa_params") or {}).get("translate_const") != 100:
                sorun.append(f"artirma_meta islemler={am.get('randaugment_islemler')} varyant={am.get('varyant')} "
                             f"translate_const={(am.get('aa_params') or {}).get('translate_const')}")
        elif "RandAugment" in eg:
            sorun.append("egitim donusumunde RandAugment var (bu kolda olmamali)")
        if tb == "baseline-onbellek384":
            if rc and (rc.get("loss") != "ce" or rc.get("aug") != "standart" or rc.get("sampler") != "yok"):
                sorun.append(f"B384 rakip_config loss={rc.get('loss')} aug={rc.get('aug')} sampler={rc.get('sampler')}")
            if "[h01]" in log or "[abl-a]" in log:
                sorun.append("B384 log'unda varyant kosucusu izi")
        elif "[h01] kayip" not in log and rc.get("loss") != "la_tau1":
            sorun.append("la_tau1 izi yok")
        if h09:
            mc = oj(d / "meta_config.json")
            oz = mc.get("oznitelikler") or []
            yas = [o for o in oz if any(y in o for y in YASAK_SUTUN)]
            ib = mc.get("ilk_egitim_batch") or {}
            if len(oz) != 18 or yas or mc.get("okunan_sutunlar") != ["age", "sex", "localization"]:
                sorun.append(f"meta_config oznitelik {len(oz)} yasak={yas} okunan={mc.get('okunan_sutunlar')}")
            if (mc.get("val_yas_eksik_orani") or 1) > 0.02:
                sorun.append(f"val yas-eksik orani {mc.get('val_yas_eksik_orani')} > 0.02 (GECERSIZ)")
            if not ib or ib.get("metadata_sifirdan_farkli_satir_orani", 0) <= 0:
                sorun.append(f"ilk egitim batch'i metadata denetimi yok/sifir: {ib}")
            if "[h09] model: MetaFuzyon" not in log:
                sorun.append("[h09] model satiri yok")
            md = oj(d / "metadata_degerlendirme.json")
            if not md or md.get("hata") or "val_bacc_meta_maskeli" not in md:
                sorun.append(f"metadata_degerlendirme.json eksik/hatali: {md.get('hata') if md else 'yok'}")
            elif abs(md.get("yeniden_fark", 1)) > 0.005:
                sorun.append(f"maskeli degerlendirme yeniden-tam {md.get('val_bacc_yeniden')} != metrics {md.get('val_bacc_metrics')}")
        bek_v = {"h09-metadata-fuzyon": "h09-metadata-fuzyon", "h09-metadata-fuzyon-384": "h09-metadata-fuzyon-384",
                 "h10-rrc-olcek-0255": "h10-rrc-olcek-0255", "h08b-geometrik-ra-224": "h08b-geometrik-ra-224",
                 K_AD: K_AD, "ebeveyn-k-onucus": K_AD, "ebeveyn-h05-onucus": "h05-cozunurluk-384"}.get(tb)
        if bek_v:
            bm = oj(d / "bellek_meta.json")
            if bm.get("varyant") != bek_v or bm.get("durum") != "bitti":
                sorun.append(f"bellek_meta varyant={bm.get('varyant')} durum={bm.get('durum')} (beklenen {bek_v}/bitti)")
        kontrol(f"LOG {d.name}", not sorun,
                f"varyant={v} val_bacc={m.get('val_bacc')} param={m.get('param_sayisi')} ob={m.get('onbellek_kisa_kenar')} "
                f"img={rc.get('img')} egitim_sure_sn={m.get('egitim_sure_sn')} epoch_sure_ort_sn={m.get('epoch_sure_ort_sn')}"
                + (f"; SORUN: {sorun}" if sorun else ""))


# ───────────────────────────── ana ─────────────────────────────
class ErisimKaydi(dict):
    """dict alt sinifi: hangi anahtarlara erisildigini kaydeder (yasakli sutun denetimi)."""
    erisilen: set = set()

    def __getitem__(self, k):
        ErisimKaydi.erisilen.add(k)
        return super().__getitem__(k)

    def get(self, k, d=None):
        ErisimKaydi.erisilen.add(k)
        return super().get(k, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onbellek", default=str(WS / "data/onbellek_256"))
    ap.add_argument("--onbellek-384", default=str(WS / "data/onbellek_384"))
    ap.add_argument("--log-denetim", nargs="+", default=None)
    ap.add_argument("--kuyruk-log", default=None)
    a = ap.parse_args()

    if a.kuyruk_log:
        dirs = [d for d in sorted((WS / "runs").glob("*/")) if (d / ".done").exists()
                and oj(d / "config.json").get("kuyruk") == a.kuyruk_log]
        if not dirs:
            print(f"[tur4-birim] kuyruk '{a.kuyruk_log}' icin damgali kosum yok")
            return 3
        a.log_denetim = (a.log_denetim or []) + [str(d) for d in dirs]
    if a.log_denetim:
        log_denetim(a.log_denetim)
        return _bitir()

    import numpy as np
    import timm
    import torch

    ob256, ob384 = Path(a.onbellek), Path(a.onbellek_384)
    veri_orij, cm_orij = R.LezyonVeriOnbellek, timm.create_model
    deger_orij, standart_orij = R.degerlendirme_donusumu, R.ARTIRMALAR["standart"]
    h09 = modul_yukle("h09_kos", WS / "varyantlar/h09-metadata-fuzyon/kos.py")
    h10 = modul_yukle("h10_kos", WS / "varyantlar/h10-rrc-olcek-0255/kos.py")
    h8b = modul_yukle("h08b_kos", WS / "varyantlar/h08b-geometrik-ra-224/kos.py")
    kmod = sys.modules["h05_abl_a_kos"]
    h05, h01, h08 = sys.modules["h05_cozunurluk_384_kos"], sys.modules["h01_la_kayip_kos"], sys.modules["h08_geometrik_ra_kos"]

    # K0
    ok = (h09.K is kmod and h10.K is kmod and h8b.K is kmod and kmod.H05 is h05 and h09.H05 is h05 and h8b.H05 is h05
          and kmod.H01 is h01 and h8b.H08 is h08 and R.KAYIPLAR.get("la_tau1") is h01.kayip_la_tau1
          and R.ARTIRMALAR.get("geo_randaug_m9") is h08.artirma_geo_randaug_m9
          and R.LezyonVeriOnbellek is veri_orij and timm.create_model is cm_orij
          and R.degerlendirme_donusumu is deger_orij and R.ARTIRMALAR["standart"] is standart_orij)
    yasak = ("class KayipLA", "cross_entropy", "def onbellek_denetle", "rakip_kos.main =", "R.main =",
             "R.degerlendirme_donusumu =", "def artirma_geo_randaug_m9", "def kayip_la_tau1", 'ARTIRMALAR["geo_randaug_m9"] =')
    yeni = {"h09-metadata-fuzyon": "varyantlar/h09-metadata-fuzyon/kos.py", "h10-rrc-olcek-0255": "varyantlar/h10-rrc-olcek-0255/kos.py",
            "h08b-geometrik-ra-224": "varyantlar/h08b-geometrik-ra-224/kos.py"}
    kopya = {k: [s for s in yasak if s in (WS / p).read_text(encoding="utf-8")] for k, p in yeni.items()}
    kopya = {k: v for k, v in kopya.items() if v}
    kontrol("K0 kayit + import sonrasi orijinaller + kopya yok", ok and not kopya,
            f"K modulu ortak={h09.K is h10.K is h8b.K is kmod}; H05/H01/H08 ortak; LezyonVeriOnbellek/timm.create_model/"
            f"standart/degerlendirme import sonrasi orijinal={R.LezyonVeriOnbellek is veri_orij and timm.create_model is cm_orij}; "
            f"yasak desen: {kopya or 'yok'}")
    pz = WS / "colab/isic34_ws_paket_tur3.zip"
    if pz.exists():
        with zipfile.ZipFile(pz) as zf:
            ic = {d["yol"]: d["sha256"] for d in json.loads(zf.read("isic34/WS/PAKET_ICERIK.json"))["dosyalar"]}
        dosyalar = ["scripts/rakip_kos.py", "scripts/onbellek_olustur.py", "varyantlar/h01-la-kayip/kos.py",
                    "varyantlar/h05-cozunurluk-384/kos.py", f"varyantlar/{K_AD}/kos.py", "varyantlar/h08-geometrik-ra/kos.py"]
        es = {f: hashlib.sha256((WS / f).read_bytes()).hexdigest() == ic.get(f"isic34/WS/{f}") for f in dosyalar}
        kontrol("K0b rakip_kos / onbellek_olustur / H01 / H05 / K / H08 kosuculari degismedi (tur3 paketi sha256)", all(es.values()), f"{es}")
    else:
        kontrol("K0b degismezlik (tur3 paketi)", None, f"{pz} yok (Colab)")

    # ── K1 H09 ──
    beklenen = json.loads((WS / "data/splits/isic2018_seed42.json").read_text(encoding="utf-8"))["dosyalar"]
    tr = R.split_oku(WS / "data/splits", "train", beklenen)
    va = R.split_oku(WS / "data/splits", "val", beklenen)
    rv = R.split_oku(WS / "data/splits", "resmi_val", beklenen)
    kd = h09.MetaKodlayici(tr)
    yas_tr = [float(r["age"]) for r in tr if r["age"].strip() and r["age"].strip().lower() not in ("nan", "unknown")]
    konum_tr = sorted({r["localization"].strip() for r in tr} - {"", "unknown"})
    bek_oz = ["yas_z", "yas_eksik", "sex_male", "sex_female"] + [f"loc_{c}" for c in konum_tr]
    ok_a = (kd.oznitelikler == bek_oz and kd.boyut == 18 and len(konum_tr) == KONUM_14
            and abs(kd.yas_ort - float(np.mean(yas_tr))) < 1e-9 and abs(kd.yas_std - float(np.std(yas_tr))) < 1e-9)
    kontrol("K1a H09 18 oznitelik; sozluk + yas ort./std yalniz train.csv", ok_a,
            f"{kd.oznitelikler}; yas ort/std {kd.yas_ort:.3f}/{kd.yas_std:.3f} (train n={len(yas_tr)} yasli, {kd.n_train_yas_eksik} eksik)")
    ErisimKaydi.erisilen = set()
    trk = [ErisimKaydi(r) for r in tr]
    vak = [ErisimKaydi(r) for r in va]
    kdk = h09.MetaKodlayici(trk)
    for r in trk + vak:
        kdk.kodla(r)
    eris = set(ErisimKaydi.erisilen)
    kaynak = {p: (WS / p).read_text(encoding="utf-8") for p in ("varyantlar/h09-metadata-fuzyon/kos.py", "scripts/tur4_metadata_tek.py")}
    grep = {p: sorted(set(re.findall(r"""['"](%s)['"]""" % "|".join(YASAK_SUTUN), s))) for p, s in kaynak.items()}
    grep = {p: v for p, v in grep.items() if v}
    kontrol("K1b H09 yasakli sutunlar okunmuyor (dinamik erisim kaydi + Grep)", eris == {"age", "sex", "localization"} and not grep,
            f"erisilen anahtarlar={sorted(eris)}; kaynakta yasakli sutun dizgesi: {grep or 'yok'} (yasak: {YASAK_SUTUN})")
    with open(WS / "data/splits/val.csv", encoding="utf-8", newline="") as f:
        val_csv = {r["image_id"]: r for r in csv.DictReader(f)}
    tr_ids = {r["image_id"] for r in tr}
    h09.MetaVeriOnbellek.kodlayici = kd
    meta_va = np.stack([kd.kodla(r) for r in va])
    rs = random.Random(20)
    ornek = rs.sample(range(len(va)), 20)
    es20 = all(np.array_equal(meta_va[i], kd.kodla(val_csv[va[i]["image_id"]])) for i in ornek)
    yas_eksik_va = sum(1 for r in va if h09._yas(r) is None) / len(va)
    rv_eksik = all(not kd.kodla(r)[[0, 2, 3] + kd.gruplar["konum"]].any() and kd.kodla(r)[1] == 1.0 for r in rv)
    kesisim = len(tr_ids & set(val_csv))
    kontrol("K1c H09 val metadata = val.csv satiri (20 ornek); train/val kesismesi yok; val yas-eksik <= %2; resmi_val tum-eksik",
            es20 and kesisim == 0 and yas_eksik_va <= 0.02 and rv_eksik,
            f"20/20 esit={es20}; train-val image_id kesisim={kesisim}; val yas-eksik={yas_eksik_va:.4f} "
            f"({sum(1 for r in va if h09._yas(r) is None)}/{len(va)}; kart '9/1504' — veri 17/1504, esik %2 altinda); "
            f"resmi_val {len(rv)} satir tum-eksik={rv_eksik}")
    aK = R.arguman_ayristir(["--run-dir", "x", "--seed", "0", "--asama", "3", "--epoch", "20", "--onbellek", str(ob384),
                             "--loss", "la_tau1", "--img", "224"])
    tf_e = R.ARTIRMALAR["standart"](aK, DC)
    tf_d = R.degerlendirme_donusumu(aK, DC)
    if (ob384 / "goruntuler_u8.npy").exists():
        satir8 = tr[:8]
        dsK_e, dsH_e = veri_orij(satir8, ob384, tf_e), h09.MetaVeriOnbellek(satir8, ob384, tf_e)
        dsK_d, dsH_d = veri_orij(va[:8], ob384, tf_d), h09.MetaVeriOnbellek(va[:8], ob384, tf_d)
        tohum(5); xk = [dsK_e[i][0] for i in range(8)]
        tohum(5); xh = [dsH_e[i][0] for i in range(8)]
        tohum(5); xkd = [dsK_d[i][0] for i in range(8)]
        tohum(5); xhd = [dsH_d[i][0] for i in range(8)]
        ilk3 = tensor_esit([x[:3] for x in xh], xk) and tensor_esit([x[:3] for x in xhd], xkd)
        kanal = all(x.shape[0] == 4 and float(x[3].abs().sum() - x[3, 0, :18].abs().sum()) == 0.0 for x in xh + xhd)
        val_kanal = all(torch.equal(xhd[i][3, 0, :18], torch.from_numpy(kd.kodla(va[i]))) for i in range(8))
        kontrol("K1d H09 4-kanal: ilk 3 kanal K'nin tf_egitim/tf_deger ciktisiyla bit-bit ayni; kanal 3 yalniz [0,:18]",
                ilk3 and kanal and val_kanal and dsH_e.egitim and not dsH_d.egitim,
                f"ilk3 esit={ilk3}; kanal3 yalniz [0,:18]={kanal}; val kanal3 = kodlama={val_kanal}; "
                f"egitim modu tespiti tr={dsH_e.egitim} va={dsH_d.egitim}")
    else:
        kontrol("K1d H09 4-kanal bit-bit", None, f"{ob384} yok (Colab'da onbellek_olustur sonrasi)")
    ds_m = h09.MetaVeriOnbellek.__new__(h09.MetaVeriOnbellek)
    ds_m.kd, ds_m.meta, ds_m.mod = kd, np.stack([kd.kodla(r) for r in tr]), "egitim_maskeli"

    def maske_dizisi(seed, n=len(tr)):
        np.random.seed(seed)
        return np.stack([ds_m.meta_vektoru(i) for i in range(n)])
    M0 = maske_dizisi(0)
    oran = {}
    for g, idx in kd.gruplar.items():
        if g == "yas":
            mask = (M0[:, 1] == 1) & (ds_m.meta[:, 1] == 0)
            tab = (ds_m.meta[:, 1] == 0)
        else:
            mask = (M0[:, idx].sum(1) == 0) & (ds_m.meta[:, idx].sum(1) > 0)
            tab = ds_m.meta[:, idx].sum(1) > 0
        oran[g] = float(mask.sum() / tab.sum())
    ds_m.mod = "tam"
    np.random.seed(0)
    val_es = all(np.array_equal(ds_m.meta_vektoru(i), ds_m.meta[i]) for i in range(500))
    ds_m.mod = "egitim_maskeli"
    kontrol("K1e H09 maske orani train ~0.1/grup (p=0.1), val 0", all(0.085 <= x <= 0.115 for x in oran.values()) and val_es,
            f"train oranlari={ {k: round(v, 4) for k, v in oran.items()} }; val/tam modda maske yok={val_es}")
    M0b, M1 = maske_dizisi(0, 2000), maske_dizisi(1, 2000)
    kontrol("K1f H09 ayni seed ayni maske dizisi, farkli seed farkli", np.array_equal(M0[:2000], M0b) and not np.array_equal(M0b, M1),
            f"ayni={np.array_equal(M0[:2000], M0b)}; s0!=s1={not np.array_equal(M0b, M1)}")
    govde = cm_orij("efficientnet_b0.ra_in1k", pretrained=False, num_classes=0)
    b0 = cm_orij("efficientnet_b0.ra_in1k", pretrained=False, num_classes=7)
    mf = h09.model_kur(cm_orij, "efficientnet_b0.ra_in1k", False, 7)
    p_b0, p_g, p_mf = (sum(x.numel() for x in m.parameters()) for m in (b0, govde, mf))
    dal = (18 * 256 + 256) + 2 * 256 + (256 * 256 + 256) + 2 * 256
    bas = (1280 + 256) * 7 + 7
    analitik = p_b0 - (1280 * 7 + 7) + dal + bas
    kontrol("K1g H09 param_sayisi = K - B0 basi + dal + bas (analitik)", p_b0 == PARAM_K and p_mf == analitik == PARAM_H09 and p_g == p_b0 - 8967,
            f"B0(7)={p_b0}; govde(0)={p_g}; MetaFuzyon={p_mf}; analitik={analitik} (dal {dal} + bas {bas}); fark K {p_mf - PARAM_K:+d}")
    from timm.data import resolve_data_config
    dc_mf, dc_b0 = resolve_data_config({}, model=mf), resolve_data_config({}, model=b0)
    mf.eval()
    with torch.no_grad():
        x = torch.randn(4, 3, 224, 224)
        m4 = torch.from_numpy(np.stack([kd.kodla(r) for r in va[:4]]))
        x4 = torch.cat([x, torch.zeros(4, 1, 224, 224)], 1)
        x4[:, 3, 0, :18] = m4
        x4m = x4.clone()
        x4m[:, 3] = 0
        x4m[:, 3, 0, 1] = 1.0
        o1, o2 = mf(x4), mf(x4m)
    kontrol("K1h H09 resolve_data_config(MetaFuzyon) = B0; ileri gecis 4 kanal -> 7 logit; tum-maskeli cikti farkli",
            dc_mf == dc_b0 and tuple(o1.shape) == (4, 7) and not torch.allclose(o1, o2),
            f"data_cfg esit={dc_mf == dc_b0} ({dc_mf.get('interpolation')}, {dc_mf.get('input_size')}); cikti {tuple(o1.shape)}; "
            f"maskeli farkli={not torch.allclose(o1, o2)}")
    with h09.yamalar(kd) as dm:
        ic_ok = R.LezyonVeriOnbellek is h09.MetaVeriOnbellek and timm.create_model is not cm_orij
        mm = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=7)
        ic_ok = ic_ok and type(mm).__name__ == "MetaFuzyon" and dm["model"] is mm
    dis_ok = R.LezyonVeriOnbellek is veri_orij and timm.create_model is cm_orij
    kontrol("K1i H09 yamalar() baglami: icerde etkin, cikista geri alinir", ic_ok and dis_ok, f"icerde={ic_ok}; cikista orijinal={dis_ok}")
    alt700 = len(R.tabakali_alt_kume(tr, 700))
    alt80 = len(R.tabakali_alt_kume(tr, 80))
    kontrol("K1j H09 BN1d tek-ornekli son egitim batch'i riski yok (n % 32 != 1)", all(n % 32 != 1 for n in (len(tr), alt700, alt80)),
            f"tam {len(tr)} % 32 = {len(tr) % 32}; duman {alt700} % 32 = {alt700 % 32}; yerel duman {alt80} % 32 = {alt80 % 32}")

    # ── K2 H10 ──
    a10 = R.arguman_ayristir(["--run-dir", "x", "--seed", "0", "--asama", "3", "--epoch", "20", "--onbellek", str(ob384),
                              "--loss", "la_tau1", "--img", "224", "--rrc-olcek", "0.255,1.0"])
    d10 = vars_fark(a10, aK)
    e10, g10 = str(R.ARTIRMALAR[a10.aug](a10, DC)), str(R.degerlendirme_donusumu(a10, DC))
    eK, gK = str(tf_e), str(tf_d)
    ok_a = (d10 == {"rrc_olcek": ("0.08,1.0", "0.255,1.0")} and e10 != eK and e10.replace("scale=(0.255, 1.0)", "scale=(0.08, 1.0)") == eK
            and g10 == gK and "scale=(0.255, 1.0)" in e10)
    kontrol("K2a H10 tek fark rrc_olcek; tf_egitim yalniz scale alaninda farkli; tf_deger = K", ok_a,
            f"arguman farki={d10}; egitim (scale degistirilince) = K: {e10.replace('scale=(0.255, 1.0)', 'scale=(0.08, 1.0)') == eK}; "
            f"degerlendirme esit={g10 == gK}")
    ims, kaynak_im = ornek_goruntuler(ob384 if (ob384 / "goruntuler_u8.npy").exists() else None)
    t10 = R.ARTIRMALAR["standart"](a10, DC)
    x0, x0b, xk = uygula(t10, ims, 0), uygula(t10, ims, 0), uygula(tf_e, ims, 0)
    kontrol("K2b H10 seed bagliligi + degisiklik etkin", tensor_esit(x0, x0b) and not tensor_esit(x0, xk),
            f"ayni seed ayni={tensor_esit(x0, x0b)}; H10 != K (ayni seed)={not tensor_esit(x0, xk)} ({kaynak_im})")

    # ── K3 H08b ──
    a8 = R.arguman_ayristir(["--run-dir", "x", "--seed", "0", "--asama", "3", "--epoch", "20", "--onbellek", str(ob384),
                             "--loss", "la_tau1", "--img", "224", "--aug", "geo_randaug_m9"])
    a8.run_dir = None
    t8 = R.ARTIRMALAR["geo_randaug_m9"](a8, DC)
    adlar = [type(t).__name__ for t in t8.transforms]
    kontrol("K3a H08b hat sirasi + ColorJitter korundu + RRC 224",
            adlar == ["RandomResizedCropAndInterpolation", "RandomHorizontalFlip", "RandomVerticalFlip", "RandAugment",
                      "ColorJitter", "MaybeToTensor", "Normalize"] and str(t8.transforms[4]) == CJ and "size=(224, 224)" in str(t8.transforms[0]),
            f"{adlar}; RRC={t8.transforms[0]}")
    ra = t8.transforms[3]
    ops = [o.name for o in ra.ops]
    tcs = {o.hparams.get("translate_const") for o in ra.ops}
    ok_b = (ops == GEO and ra.num_layers == 2 and ra.choice_weights is None and tcs == {100}
            and all(o.magnitude == 9 and o.magnitude_std == 0.5 and o.prob == 0.5 for o in ra.ops))
    kontrol("K3b H08b RA islemleri tam GEO, n=2 m=9 mstd=0.5 p=0.5, translate_const=100", ok_b,
            f"islemler={ops}; n={ra.num_layers}; translate_const={tcs}")
    kalan = [str(t) for t in t8.transforms if type(t).__name__ != "RandAugment"]
    kontrol("K3c H08b RA disindaki ogeler K hattiyla ayni", kalan == [str(t) for t in tf_e.transforms], f"{len(kalan)} oge")
    kontrol("K3d H08b tf_deger = K", str(R.degerlendirme_donusumu(a8, DC)) == gK, "degerlendirme dizgesi bit-bit ayni")
    y0, y0b, y1 = uygula(t8, ims, 0), uygula(t8, ims, 0), uygula(t8, ims, 1)
    kontrol("K3e H08b seed bagliligi + degisiklik etkin", tensor_esit(y0, y0b) and not tensor_esit(y0, y1) and not tensor_esit(y0, xk),
            f"ayni={tensor_esit(y0, y0b)}; s0!=s1={not tensor_esit(y0, y1)}; H08b!=K={not tensor_esit(y0, xk)}")
    d8 = {k: v for k, v in vars_fark(a8, aK).items() if k != "run_dir"}
    kontrol("K3f H08b tek fark aug", d8 == {"aug": ("standart", "geo_randaug_m9")}, f"arguman farki={d8}")
    from timm.data.auto_augment import rand_augment_transform
    from PIL import Image
    rs_ = np.random.RandomState(0)
    sure = {}
    for px in (224, 384):
        r_ = rand_augment_transform("rand-m9-mstd0.5-inc1", h08.aa_params_timm(px, DC), transforms=list(GEO))
        im = Image.fromarray((rs_.rand(px, px, 3) * 255).astype("uint8"))
        random.seed(0)
        t0 = time.perf_counter()
        for _ in range(300):
            r_(im)
        sure[px] = time.perf_counter() - t0
    kontrol("K3g H08b CPU sure orani 224^2 / 384^2 (yalniz bilgi; kart ~0.34)", True,
            f"300 ornek: 224 {sure[224]:.2f}s, 384 {sure[384]:.2f}s -> oran {sure[224] / sure[384]:.2f}")

    # ── K4 komutlar ──
    tk = modul_yukle("tur4_kuyruk_olustur", WS / "scripts/tur4_kuyruk_olustur.py")
    t3 = oku_jsonl(WS / "kuyruk/tur3.jsonl")
    t2 = oku_jsonl(WS / "kuyruk/tur2.jsonl")
    k3 = oku_jsonl(WS / "kuyruk/k3-baseline.jsonl")
    t3K = {(j["asama"], j["seed"]): j for j in t3 if taban_ad(j["varyant"]) == K_AD}
    t3R = {j["seed"]: j for j in t3 if j["varyant"] == "ebeveyn-h05-onucus"}
    t2H = {(j["asama"], j["seed"]): j for j in t2 if taban_ad(j["varyant"]) == "h05-cozunurluk-384"}
    k3B = {(j["asama"], j["seed"]): j for j in k3}
    OB384, OB256 = COLAB.onbellek_384, "/content/isic34/data/onbellek_256"
    tum_kollar = {"tur4c": tk.KOSULLU_PLAN["tur4c"], "tur4d": tk.KOSULLU_PLAN["tur4d"], "tur4yc": tk.KOSULLU_PLAN["tur4yc"]}
    planlar = {ad: tk.satirlar(COLAB, ad, tum_kollar.get(ad, [])) for ad in tk.PLAN_ADLARI}
    sorun = []

    def kars(j, ref, bek_ek, bek_deg, bek_betik, etiket, kural_ref=True, zaman_ref=False):
        bv, dv = arg_sozluk(j["komut"])
        br, dr = arg_sozluk(ref["komut"])
        ek, eksik, degisen = fark(dv, dr)
        if ek != bek_ek or eksik or {k: v[1] for k, v in degisen.items()} != bek_deg or bv != bek_betik:
            sorun.append(f"{j['varyant']} s{j['seed']} vs {etiket}: ek={ek} eksik={eksik} degisen={degisen} betik={bv}")
        if kural_ref and j["kural"] != ref["kural"]:
            sorun.append(f"{j['varyant']} s{j['seed']}: kural != {etiket}")
        if zaman_ref and j["zaman_siniri_dk"] != ref["zaman_siniri_dk"]:
            sorun.append(f"{j['varyant']} s{j['seed']}: zaman != {etiket}")

    for ad, plan in planlar.items():
        refk = {j["seed"]: j for j in plan if j["varyant"] == tk.REF_K}
        for j in plan:
            k, tb, s = (j["asama"], j["seed"]), taban_ad(j["varyant"]), j["seed"]
            K3s0 = t3K[(3, "0")]
            if j["varyant"] == tk.REF_K:
                kars(j, t3K[k], {}, {}, tk.K_BETIK, "tur3 K on-ucus", zaman_ref=True)
            elif j["varyant"] == tk.REF_H05:
                kars(j, t3R[s], {}, {}, tk.H05_BETIK, "tur3 ebeveyn-h05-onucus", zaman_ref=True)
            elif tb == K_AD:
                kars(j, K3s0, {}, {"--seed": s}, tk.K_BETIK, "tur3 K s0 (yalniz seed)", zaman_ref=True)
                if j["varyant"] != K_AD or s not in ("3", "4"):
                    sorun.append(f"{ad}: K satiri {j['varyant']} s{s}")
            elif tb == tk.B384:
                ref = k3B.get(k) or k3B[(3, "0")]
                kars(j, ref, {}, {"--onbellek": OB384} if k in k3B else {"--onbellek": OB384, "--seed": s}, tk.RAKIP_BETIK,
                     "k3-baseline (yalniz onbellek)", zaman_ref=True)
            elif tb == tk.H09Y:
                if j["asama"] == 2:
                    ref = {jj["seed"]: jj for jj in plan if jj["varyant"] == tk.REF_H05}[s]
                else:
                    ref = t2H.get(k) or t2H[(3, "0")]
                bek_deg = {} if (j["asama"] == 2 or k in t2H) else {"--seed": s}
                kars(j, ref, {}, bek_deg, "varyantlar/h09-metadata-fuzyon/kos.py", "H05 (yalniz kosucu)")
            else:
                ekler = {tk.H09: {}, tk.H10: {"--rrc-olcek": "0.255,1.0"}, tk.H08B: {"--aug": "geo_randaug_m9"}}[tb]
                betik = tk.KOLLAR[tb][1]
                if j["asama"] == 2:
                    ref, bek_deg = refk[s], {}
                elif k in t3K:
                    ref, bek_deg = t3K[k], {}
                else:  # s3,s4 UZAT: K s0 satiri, yalniz seed
                    ref, bek_deg = K3s0, {"--seed": s}
                kars(j, ref, ekler, bek_deg, betik, "K")
            eb_tab = tk.KOLLAR[tb][4] if tb in tk.KOLLAR else None
            bek_eb = (eb_tab or {}).get(j["asama"], {}).get(s)
            if j["ebeveyn"] != bek_eb:
                sorun.append(f"{ad} {j['varyant']} s{s}: ebeveyn {j['ebeveyn']} != {bek_eb}")
        kart3 = {}
        for j in plan:
            if j["asama"] == 3 and taban_ad(j["varyant"]) in (tk.H09, tk.H10, tk.H08B, tk.H09Y, tk.B384):
                kart3.setdefault(j["varyant"], set()).add(j["seed"])
        for v, ss in kart3.items():
            if ss not in ({"0", "1", "2"}, {"3", "4"}, {"0", "1", "2", "3", "4"}):
                sorun.append(f"{ad} {v}: tam asama seed kumesi {sorted(ss)} ebeveynle ayni degil (M5)")
    say = {ad: len(p) for ad, p in planlar.items()}
    sira_a = [(j["asama"], j["varyant"], j["seed"]) for j in planlar["tur4a"] if j["asama"] == 3]
    ok_sira = sira_a == [(3, K_AD, "3"), (3, K_AD, "4"), (3, tk.B384, "0"), (3, tk.B384, "1"), (3, tk.B384, "2")] and \
        [x for x in planlar["tur4a-v2"]] == [x for x in planlar["tur4a"] if x["asama"] == 3]
    kontrol("K4a tur4 planlari: tek fark kartin argumani / onbellek; ref kollari = tur3 satirlari; ebeveyn id; M5 seed kumesi",
            not sorun and ok_sira, f"satir sayilari={say}; tur4a asama-3 sirasi K s3,s4 -> B384 s0-2 ve tur4a-v2 = tur4a asama 3: {ok_sira}"
            + (f"; SORUN: {sorun[:6]}" if sorun else ""))
    for f in sorted((WS / "kuyruk").glob("tur4*.jsonl")):
        ad = f.stem
        mevcut = oku_jsonl(f)
        if ad in tk.KOSULLU_PLAN:
            tam_plan = {(j["varyant"], j["seed"]): j for j in planlar[ad]}
            ok = all(tam_plan.get((j["varyant"], j["seed"])) == j for j in mevcut)
        else:
            ok = mevcut == planlar.get(ad)
        kontrol(f"K4c kuyruk/{ad}.jsonl = plan (Colab yollari)", ok, f"{len(mevcut)} satir")
    ebler = sorted({j["ebeveyn"] for p in planlar.values() for j in p if j["ebeveyn"]})
    if (WS / "runs" / ebler[0]).exists():
        kotu = []
        for e in ebler:
            dn = oj(WS / "runs" / e / ".done")
            if dn.get("rc") != 0:
                kotu.append(e)
        kontrol("K4d ebeveyn kosumlari damgali rc=0", not kotu, f"{len(ebler)} ebeveyn id" + (f"; SORUN {kotu}" if kotu else ""))
    else:
        kontrol("K4d ebeveyn kosumlari damgali", None, "runs/ ebeveyn kosumlari bu makinede yok (Colab)")

    # ── K5 plasebo korumalari (alt surec; --veri-kok /yok -> koruma calismazsa da egitim baslamaz) ──
    bos = WS / "runs" / "_birim_kontrol_bos"

    def red_mi(betik, ek, beklenen):
        r = subprocess.run([sys.executable, betik, "--veri-kok", str(WS / "YOK_KLASOR"), "--run-dir", str(bos),
                            "--cihaz", "cpu"] + ek, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(WS))
        cikti = (r.stdout or "") + (r.stderr or "")
        return r.returncode != 0 and beklenen in cikti
    B9, B10, B8 = ("varyantlar/h09-metadata-fuzyon/kos.py", "varyantlar/h10-rrc-olcek-0255/kos.py",
                   "varyantlar/h08b-geometrik-ra-224/kos.py")
    o384, o256 = ["--onbellek", str(ob384)], ["--onbellek", str(ob256)]
    L = ["--loss", "la_tau1"]
    durum = [
        ("h09 --img yok", red_mi(B9, L + o384, "--img 224")),
        ("h09 --img 320", red_mi(B9, L + o384 + ["--img", "320"], "--img 224")),
        ("h09 onbellek_256 (K denetimi)", red_mi(B9, L + o256 + ["--img", "224"], "kisa_kenar=256")),
        ("h09 + cosine (K denetimi)", red_mi(B9, L + o384 + ["--img", "224", "--zamanlayici", "cosine"], "yalniz onbellegi")),
        ("h09 --loss ce (K denetimi)", red_mi(B9, o384 + ["--img", "224"], "--loss la_tau1")),
        ("h09-384 onbellek_256 (H05 denetimi)", red_mi(B9, L + o256 + ["--img", "384"], "kisa_kenar=256")),
        ("h10 --rrc-olcek yok", red_mi(B10, L + o384 + ["--img", "224"], "plasebo")),
        ("h10 --rrc-olcek 0.3,1.0", red_mi(B10, L + o384 + ["--img", "224", "--rrc-olcek", "0.3,1.0"], "kart tek degeri")),
        ("h10 --img 384 (K denetimi)", red_mi(B10, L + o384 + ["--img", "384", "--rrc-olcek", "0.255,1.0"], "--img 224")),
        ("h10 onbellek_256", red_mi(B10, L + o256 + ["--img", "224", "--rrc-olcek", "0.255,1.0"], "kisa_kenar=256")),
        ("h08b --aug yok", red_mi(B8, L + o384 + ["--img", "224"], "plasebo")),
        ("h08b --img yok", red_mi(B8, L + o384 + ["--aug", "geo_randaug_m9"], "--img 224")),
        ("h08b --img 384", red_mi(B8, L + o384 + ["--img", "384", "--aug", "geo_randaug_m9"], "--img 224")),
        ("h08b + cosine", red_mi(B8, L + o384 + ["--img", "224", "--aug", "geo_randaug_m9", "--zamanlayici", "cosine"], "yalniz artirma")),
        ("h08b + rrc 0.255", red_mi(B8, L + o384 + ["--img", "224", "--aug", "geo_randaug_m9", "--rrc-olcek", "0.255,1.0"], "yalniz artirma")),
        ("h08b onbellek_256", red_mi(B8, L + o256 + ["--img", "224", "--aug", "geo_randaug_m9"], "kisa_kenar=256")),
    ]
    if bos.exists():
        import shutil
        shutil.rmtree(bos, ignore_errors=True)
    if not (ob256 / "onbellek.json").exists():
        durum = [d for d in durum if "256" not in d[0]]
        print("[tur4-birim] not: onbellek_256 yok -> 256 korumasi alt testleri atlandi (dizin yok hatasi da reddeder)")
    kontrol("K5 plasebo/ikinci-degisken/yanlis-onbellek korumalari", all(d[1] for d in durum),
            "; ".join(f"{d[0]}: {'reddedildi' if d[1] else 'REDDEDILMEDI'}" for d in durum))

    # ── K6 zaman damgasi ──
    kartlar = ["hipotezler/H09.md", "hipotezler/H10.md", "hipotezler/H08b.md", "hipotezler/SIRALAMA.md"]
    tk_ = max((WS / k).stat().st_mtime for k in kartlar)
    for bj in sorted((WS / "kuyruk").glob("tur4*.beklenti.json")):
        ad = bj.name[: -len(".beklenti.json")]
        jl = WS / "kuyruk" / f"{ad}.jsonl"
        tb_ = bj.stat().st_mtime
        if (WS / "PAKET_ICERIK.json").exists() and abs(tb_ - tk_) < 2:
            kontrol(f"K6 {ad} zaman damgasi", None, "mtime'lar esit (zip acilimi) — kanit yerel WS'de")
            continue
        if not jl.exists():
            kontrol(f"K6 {ad} zaman damgasi kart < beklenti", tk_ < tb_, f"kart {tk_:.0f} < beklenti {tb_:.0f} (kuyruk henuz yok)")
            continue
        tj = jl.stat().st_mtime
        kontrol(f"K6 {ad} zaman damgasi kart < beklenti < kuyruk", tk_ < tb_ < tj,
                f"kart {tk_:.0f} < beklenti {tb_:.0f} < kuyruk {tj:.0f} (fark {tb_ - tk_:.0f}s / {tj - tb_:.0f}s)")
    return _bitir()


def _bitir():
    kaldi = [s for s, d in SONUC if d == "KALDI"]
    atl = [s for s, d in SONUC if d == "ATLANDI"]
    gecti = sum(1 for _, d in SONUC if d == "GECTI")
    print(f"\n[tur4-birim] {gecti}/{len(SONUC)} GECTI" + (f"; ATLANDI: {atl}" if atl else "") + (f"; KALDI: {kaldi}" if kaldi else ""))
    return 1 if kaldi else 0


if __name__ == "__main__":
    sys.exit(main())
