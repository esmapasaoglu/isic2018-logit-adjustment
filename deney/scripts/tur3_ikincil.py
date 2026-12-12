#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur3_ikincil.py — K4 tur 3 (ebeveyn H05 `h05-cozunurluk-384`) ikincil analizleri ve ON-KAYITLI kurallarin mekanik
degerlendirmesi (tur2_ikincil.py'nin olcum fonksiyonlari modul olarak kullanilir — kopya yok). Yeni egitim YOK.
Karar ONERISI degil: kartlarin/SIRALAMA'nin kuralini betikle uygular; nihai karar deney-tahlilci'nindir.

Okur (yalniz): runs/*/{gecmis.csv, val_pred.csv, config.json, .done, rakip_config.json, stdout.log, bellek_meta.json,
               lr_denetim.json, artirma_meta.json} + data/splits/train.csv (pi). test.csv ve test anahtarlarina DOKUNMAZ.

Uc bolum (--bolum ile secilir; varsayilan hepsi):
 [kart]  H07 h07-cosine-lr, H08 h08-geometrik-ra vs referans H05 (sabit: 20261202-174254 / -183059 / -191806
         _h05-cozunurluk-384_s0/1/2; tur3b sonrasi s3,s4 de eklenir -> UZAT'ta n=5 otomatik). Eslestirilmis seed'lerde:
         val_bacc, son5 (ep 16-20), en_iyi_eksi_son5, AUC (makro + 7 sinif), geri-ayar BAcc, acc/nll/ece, recall,
         DF->NV / MEL->NV / BKL->MEL oranlari, nll_min_epoch, train_loss_son, en_iyi_epoch; d_LA_ref bilgi satiri.
         d5b = ort_s(son5_V,s - val_bacc_H05,s)  (H07 karti; = d5 - ebeveyn secim iyimserligi).
   Kural (kartlar H07/H08 "Oldurme kurali", SIRALAMA Tur 3 "ortak karar protokolu"):
   INCELE: db > tavan_b veya d5 > tavan_5 veya (H07) d5b > 0.020 veya dAUC_makro > +0.020 veya mutlak val_bacc > 0.84
           (H07: tavan_b 0.020, tavan_5 0.045; H08: 0.040 / 0.040)
   OLDUR : db <= +0.005 veya d5 <= 0 veya AUC COKUSU [(dAUC <= -0.010 ve k_AUC- >= ceil(2n/3)) veya dMEL <= -0.025]
           veya on-ucus epoch_sure_ort orani > 1.5 (ref `ebeveyn-h05-onucus`, ayni kuyruk)
   TUT   : H07: db >= +0.010 ve d5b >= 0.000 ve k >= ceil(2n/3);  H08: db >= +0.010 ve d5 >= +0.010 ve k >= ceil(2n/3)
           (INCELE ve AUC cokusu yoksa)
   UZAT  : diger (n<5) -> varyant s3,s4 (ebeveyn H05 s3,s4 tur3b'den); n>=5'te TUT degilse OLDUR
   (k esigi ceil(2n/3): n=3 -> 2 (kartlarin 'k >= 2' / 'k_AUC- >= 2'), n=5 -> 4; tur2_ikincil ile ayni kural.)
   Iddia etiketleri (karar degil): "temsil kazanci" = dAUC > 0 ve k_AUC+ >= ceil(2n/3) ve d_geri_ayar >= +0.010;
     H07 "kararlilik bulgusu" = d(en_iyi - son5) <= -0.010 ve son5 seed std(V) <= std(H05).
   PROTOKOL HATASI (kosum gecersiz): onbellek_kisa_kenar != 384 veya rakip_config img != 384; H07 gecmis.csv lr sutunu
     cosine formulune uymuyor (kart yan-etki (1)); H08 egitim_donusumu RandAugment islemleri != GEO; digerlerinde lr sabit degil.
   Kart-ozel UYARI (karar degistirmez): egitim_sure_sn ust (H07 1800/3000/4500, H08 1800/3500/5400), tam egitim sure orani
     vs H05 > 1.5, ECE artisi > +5 puan (M7 odunlesim), seed std > 2x ebeveyn, en iyi epoch dagilimi.
 [ablasyon] A(a) h05-abl-a-onbellek384-img224 = K (SIRALAMA Tur 3 "A(a) okuma ve kayit kurali"; KARAR URETMEZ):
   d_kaynak = ort_s(K_s - H01_s); d_coz = ort_s(H05_s - K_s); k_coz = #{s: H05_s > K_s} (val_bacc; ayni ayristirma
   makro/MEL/BKL AUC, geri-ayar BAcc, son5 icin). H01 sabit: 20261202-115232 / -121201 / -123126 (+ tur3b s3,s4).
   E1 "cozunurluk etkisi": d_coz >= +0.010 ve k_coz >= ceil(2n/3); E2 "kaynak-ayrintisi etkisi": d_coz <= +0.005 ve
   d_kaynak >= +0.010; E3 "ayristirilamadi": diger. Not "K > H05": d_coz < 0 ve k_coz <= floor(n/3).
   Saglik (GECERSIZ -> -v2): rakip_config img 224, onbellek_meta kisa_kenar 384 / [512, 384], split_hash H01 ile ayni;
   tam egitim sure orani vs H01 in [0.9, 1.6] ve vs H05 < 0.8; ON-UCUS PLASEBO KAPISI: toplam sure (.done sure_sn) orani
   vs ebeveyn-h05-onucus <= 0.8 (kuyruk/tur3.beklenti.json TEKNIK NOT 2); val_bacc ort in [0.62, 0.84].
 [guc]   Guc uzatmasi H05 vs H01 (SIRALAMA Tur 3; karar degistirmez, M9): db5 = ort(H05 - H01) n=5, k, eslestirilmis t p
   (duzeltmesiz). "n=5'te tutarli": db5 >= +0.010 ve k >= 4/5; "kucuk etki": +0.005 < db5 < +0.010; "n=5'te dogrulanmadi":
   db5 <= +0.005; db5 >= +0.010 ama k < 4 -> "tanimsiz bant (tahlilciye)". n<5 -> "eksik".

Kullanim (WS kokunden):
  python scripts/tur3_ikincil.py                                   # -> sonuclar/tur3-ikincil.csv
  python scripts/tur3_ikincil.py --bolum guc --cikti sonuclar/tur3-guc.csv
  python scripts/tur3_ikincil.py --bolum kart --varyant h05-cozunurluk-384 --cikti sonuclar/tur3-ozdenetim.csv  # d=0
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]


def _modul(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


T2 = _modul("tur2_ikincil_yard", WS / "scripts/tur2_ikincil.py")
SINIF, LA_REF_SABIT, KIRMIZI = T2.SINIF, T2.LA_REF_SABIT, T2.KIRMIZI
oku_json, olcumler, gecmis_oku, val_pred_oku, ort_std, tek_sec = (T2.oku_json, T2.olcumler, T2.gecmis_oku,
                                                                  T2.val_pred_oku, T2.ort_std, T2.tek_sec)

H05_SABIT = {"0": "20261202-174254_h05-cozunurluk-384_s0", "1": "20261202-183059_h05-cozunurluk-384_s1",
             "2": "20261202-191806_h05-cozunurluk-384_s2"}
H01_SABIT = dict(T2.REF_SABIT)
H05_GERI_AYAR_KART = 0.7070
ONUCUS_REF = "ebeveyn-h05-onucus"
ABL = "h05-abl-a-onbellek384-img224"
GEO = ["Rotate", "ShearX", "ShearY", "TranslateXRel", "TranslateYRel"]
SON_EK = {1: "-duman", 2: "-onucus", 3: ""}
KART = {
    "h07-cosine-lr": {"hipotez": "H07", "tavan_b": 0.020, "tavan_5": 0.045, "tavan_5b": 0.020, "tut_5b": True, "sure": 1.5,
                      "sure_ust": {1: 1800, 2: 3000, 3: 4500}, "oran3": 1.5, "lr": "cosine", "geo": False},
    "h08-geometrik-ra": {"hipotez": "H08", "tavan_b": 0.040, "tavan_5": 0.040, "tavan_5b": None, "tut_5b": False, "sure": 1.5,
                         "sure_ust": {1: 1800, 2: 3500, 3: 5400}, "oran3": 1.5, "lr": "sabit", "geo": True},
}
KART_DISI = {"hipotez": "-", "tavan_b": 0.040, "tavan_5": 0.040, "tavan_5b": None, "tut_5b": False, "sure": 1.5,
             "sure_ust": {}, "oran3": None, "lr": "sabit", "geo": False}
METR = (["val_bacc", "son5", "en_iyi_eksi_son5", "en_iyi_epoch", "geri_ayar_bacc", "auc_makro"]
        + [f"auc_{c}" for c in SINIF] + ["acc", "nll", "ece", "nll_min_epoch", "train_loss_son"]
        + [f"recall_{c}" for c in SINIF] + ["DF_NV", "MEL_NV", "BKL_MEL"])


def karisiklik(d: Path):
    import numpy as np
    _, y, t, _ = val_pred_oku(d)
    i = {c: k for k, c in enumerate(SINIF)}

    def oran(a, b):
        s = y == i[a]
        return float((t[s] == i[b]).mean()) if s.any() else float("nan")
    return {"DF_NV": oran("DF", "NV"), "MEL_NV": oran("MEL", "NV"), "BKL_MEL": oran("BKL", "MEL")}


def olc(d: Path, log_pi):
    m = olcumler(d, log_pi)
    m.update(karisiklik(d))
    m["_dir"] = d
    m["_lr"] = [r["lr"] for r in gecmis_oku(d)]
    m["_done"] = oku_json(d / ".done") or {}
    m["_rc"] = oku_json(d / "rakip_config.json") or {}
    return m


def kosumlar_hepsi(kok: Path):
    K = T2.basarili(T2.tum_kosumlar(kok))
    return K


def ref_kume(K, ad, sabit, son, log_pi):
    """Sabit s0-s2 id'leri + varsa ek seed'ler (s3,s4: tur3b). -> {seed: olcum}"""
    if ad not in K:
        raise SystemExit(f"HATA: referans '{ad}' icin damgali kosum yok")
    out = {}
    for s, L in K[ad].items():
        if s in sabit:
            sec = [d for d in L if d.name == sabit[s]]
            if not sec:
                raise SystemExit(f"HATA: {ad} s{s} sabit kosum {sabit[s]} damgali bulunamadi")
            out[s] = sec[0]
        else:
            out[s] = tek_sec(L, ad, s, son)
    eksik = [i for s, i in sabit.items() if s not in out]
    if eksik:
        raise SystemExit(f"HATA: {ad} sabit kosumlar eksik: {eksik}")
    return {s: olc(d, log_pi) for s, d in out.items()}


def cos_beklenen(T, lr0=1e-4):
    lr_min = lr0 * 0.01
    return [lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * (e - 1) / T)) for e in range(1, T + 1)]


def lr_uyum(lr, tur):
    if tur == "cosine":
        b = cos_beklenen(len(lr))
        return max(abs(x - y) / y for x, y in zip(lr, b)) <= 0.005 and (len(lr) < 2 or lr[1] < lr[0])
    return all(abs(x - 1e-4) <= 1e-9 for x in lr)


def ra_islemleri(rc: dict):
    return re.findall(r"AugmentOp\(name=(\w+),", rc.get("egitim_donusumu", ""))


def p_eslestirilmis(farklar):
    farklar = [x for x in farklar if x is not None and not math.isnan(x)]
    if len(farklar) < 2:
        return float("nan")
    try:
        from scipy import stats
        return float(stats.ttest_1samp(farklar, 0.0).pvalue)
    except Exception:
        return float("nan")


class Yazici:
    def __init__(self):
        self.satirlar, self.ozet = [], []

    def ekle(self, bolum, varyant, hip, grup, metrik, degerler: dict, seeds, not_=""):
        o, sd, n = ort_std([degerler.get(s) for s in seeds])
        r = {"bolum": bolum, "varyant": varyant, "hipotez": hip, "grup": grup, "metrik": metrik, "ort": o, "std": sd,
             "n": n, "not": not_}
        for s in seeds:
            r[f"s{s}"] = degerler.get(s)
        self.satirlar.append(r)
        return o

    def kural(self, bolum, varyant, hip, metrik, deger, n, not_):
        self.satirlar.append({"bolum": bolum, "varyant": varyant, "hipotez": hip, "grup": "kural", "metrik": metrik,
                              "ort": deger, "std": float("nan"), "n": n, "not": not_})

    def yaz(self, out: Path):
        out.parent.mkdir(parents=True, exist_ok=True)
        sut = ["bolum", "varyant", "hipotez", "grup", "metrik", "ort", "std", "n"] + \
              sorted({k for r in self.satirlar for k in r if k.startswith("s") and k[1:].isdigit()}, key=lambda x: int(x[1:])) + ["not"]
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sut, extrasaction="ignore")
            w.writeheader()
            for r in self.satirlar:
                w.writerow({k: (f"{x:.6f}" if isinstance(x, float) and not math.isnan(x) else ("" if isinstance(x, float) else x))
                            for k, x in r.items()})


def esle(var, ref, ad):
    seeds = sorted(set(var) & set(ref), key=int)
    for s in seeds:
        assert var[s]["ids"] == ref[s]["ids"], f"{ad} s{s}: val_pred sirasi referansla ayni degil"
        for kim, m in (("V", var[s]), ("R", ref[s])):
            if abs(m["val_bacc"] - m["gecmis_max"]) > 1e-4:
                print(f"UYARI: {ad} {kim} s{s} val_pred BAcc {m['val_bacc']:.5f} != gecmis max {m['gecmis_max']:.5f}")
    return seeds, sorted(set(var) ^ set(ref), key=int)


def onucus_oran(K, v_ad, ref_ad):
    """(epoch orani, toplam .done sure orani, not) — ayni kuyruktaki referans kolu."""
    import numpy as np
    if v_ad not in K or ref_ad not in K:
        return float("nan"), float("nan"), "on-ucus kosumu yok"
    vdirs = [d for L in K[v_ad].values() for d in L]
    kuy = {(oku_json(d / "config.json") or {}).get("kuyruk") for d in vdirs}
    rtum = [d for L in K[ref_ad].values() for d in L]
    rdirs = [d for d in rtum if (oku_json(d / "config.json") or {}).get("kuyruk") in kuy] or rtum
    ve = np.mean([np.mean([r["epoch_sure_sn"] for r in gecmis_oku(d)]) for d in vdirs])
    re_ = np.mean([np.mean([r["epoch_sure_sn"] for r in gecmis_oku(d)]) for d in rdirs])
    vt = np.mean([(oku_json(d / ".done") or {}).get("sure_sn", 0) for d in vdirs])
    rt = np.mean([(oku_json(d / ".done") or {}).get("sure_sn", 0) for d in rdirs])
    return float(ve / re_), float(vt / rt), (f"epoch: {v_ad} {ve:.1f}s / {ref_ad} {re_:.1f}s (n={len(vdirs)}/{len(rdirs)}); "
                                             f"toplam: {vt:.0f}s / {rt:.0f}s = {vt / rt:.2f}")


def egitim_sure(m):
    return ((m["_done"].get("metrics") or {}).get("egitim_sure_sn"))


# ───────────────────────────── [kart] ─────────────────────────────
def bolum_kart(a, K, KOS, ref, log_pi, Y):
    import numpy as np
    for v in a.varyant:
        kart = KART.get(v, KART_DISI)
        hip = kart["hipotez"]
        notlar, protokol = [], []
        for asama in (1, 2, 3):
            for s, L in K.get(v + SON_EK[asama], {}).items():
                for d in L:
                    mt = (oku_json(d / ".done") or {}).get("metrics") or {}
                    rc = oku_json(d / "rakip_config.json") or {}
                    ust = kart["sure_ust"].get(asama)
                    if ust and mt.get("egitim_sure_sn", 0) > ust:
                        notlar.append(f"{d.name} egitim_sure_sn {mt.get('egitim_sure_sn')} > kart {ust}")
                    if mt.get("onbellek_kisa_kenar") != 384 or rc.get("img") != 384:
                        protokol.append(f"{d.name} onbellek {mt.get('onbellek_kisa_kenar')} / img {rc.get('img')} (384/384 bekleniyor)")
                    lr = [r["lr"] for r in gecmis_oku(d)]
                    if not lr_uyum(lr, kart["lr"]):
                        protokol.append(f"{d.name} lr sutunu '{kart['lr']}' degil: {[f'{x:.3e}' for x in lr]}")
                    if kart["geo"] and ra_islemleri(rc) != GEO:
                        protokol.append(f"{d.name} RandAugment islemleri {ra_islemleri(rc)} != {GEO}")
                    if not kart["geo"] and "RandAugment" in rc.get("egitim_donusumu", ""):
                        protokol.append(f"{d.name} beklenmeyen RandAugment")
        basarisiz = [f"{d.name} rc={j.get('rc')}" for d, c, j in KOS
                     if c["varyant"] in (v + "-duman", v + "-onucus", v) and j.get("rc") != 0]
        if basarisiz:
            notlar.append(f"basarisiz kosumlar: {basarisiz}")
        if v not in K:
            print(f"[tur3-ikincil] {v}: damgali tam kosum yok — atlandi")
            Y.ozet.append(("kart", v, hip, "VERI YOK", "", f"notlar={notlar or '-'}"))
            continue
        var_dir = {s: tek_sec(L, v, s, a.son_kosum) for s, L in K[v].items()}
        var = {s: olc(d, log_pi) for s, d in var_dir.items()}
        seeds, eslesmeyen = esle(var, ref, v)
        n = len(seeds)
        for met in METR:
            Y.ekle("kart", v, hip, "varyant", met, {s: var[s][met] for s in seeds}, seeds)
            Y.ekle("kart", v, hip, "referans", met, {s: ref[s][met] for s in seeds}, seeds, a.referans)
        D = {met: Y.ekle("kart", v, hip, "delta", f"d_{met}", {s: var[s][met] - ref[s][met] for s in seeds}, seeds,
                         "geri-ayar: argmax(log p + log pi); varyant - H05" if met == "geri_ayar_bacc" else "")
             for met in METR}
        d5b = Y.ekle("kart", v, hip, "delta", "d5b", {s: var[s]["son5"] - ref[s]["val_bacc"] for s in seeds}, seeds,
                     "son5_V - val_bacc_H05 (secimsiz kazanc; H07 TUT ayagi)")
        dla = Y.ekle("kart", v, hip, "delta", "d_LA_ref", {s: var[s]["val_bacc"] - LA_REF_SABIT[s] for s in seeds
                                                          if s in LA_REF_SABIT}, [s for s in seeds if s in LA_REF_SABIT],
                     "bilgi: V - (baseline + post-hoc LA tau=1)")
        db, d5, dauc, dmel = D["val_bacc"], D["son5"], D["auc_makro"], D["auc_MEL"]
        k = sum(1 for s in seeds if var[s]["val_bacc"] > ref[s]["val_bacc"])
        k_auc_neg = sum(1 for s in seeds if var[s]["auc_makro"] < ref[s]["auc_makro"])
        k_auc_pos = sum(1 for s in seeds if var[s]["auc_makro"] > ref[s]["auc_makro"])
        k_esik = math.ceil(2 * n / 3) if n else 99
        vb_ort = float(np.mean([var[s]["val_bacc"] for s in seeds])) if seeds else float("nan")
        vb_max = max([var[s]["val_bacc"] for s in seeds], default=float("nan"))
        sd_v, sd_r = ort_std([var[s]["val_bacc"] for s in seeds])[1], ort_std([ref[s]["val_bacc"] for s in seeds])[1]
        sd5_v, sd5_r = ort_std([var[s]["son5"] for s in seeds])[1], ort_std([ref[s]["son5"] for s in seeds])[1]
        ep_dag = [int(var[s]["en_iyi_epoch"]) for s in seeds]
        p = p_eslestirilmis([var[s]["val_bacc"] - ref[s]["val_bacc"] for s in seeds])

        oran, oran_top, oran_not = onucus_oran(K, f"{v}-onucus", a.onucus_ref)
        Y.kural("kart", v, hip, "onucus_epoch_sure_orani", oran, 1, oran_not)
        es_v = ort_std([egitim_sure(var[s]) for s in seeds])[0]
        es_r = ort_std([egitim_sure(ref[s]) for s in seeds])[0]
        oran3 = es_v / es_r if es_r and not math.isnan(es_r) else float("nan")
        Y.kural("kart", v, hip, "tam_egitim_sure_orani", oran3, n, f"{es_v:.0f}s / H05 {es_r:.0f}s (kart <= {kart['oran3']}; tek tanim)")
        if kart["oran3"] and oran3 > kart["oran3"]:
            notlar.append(f"tam egitim sure orani {oran3:.2f} > kart {kart['oran3']}")
        bm = [oku_json(var_dir[s] / "bellek_meta.json") for s in seeds]
        if any(bm):
            Y.kural("kart", v, hip, "gpu_bellek_max_allocated_mb",
                    ort_std([b.get("gpu_bellek_max_allocated_mb") for b in bm if b])[0], sum(1 for b in bm if b),
                    "bellek_meta.json (H05 ebeveyn ~ ayni olmali)")
        if D["ece"] > 0.05:
            notlar.append(f"dECE {D['ece']:+.4f} > +0.05 (M7 odunlesim)")
        if sd_r and not math.isnan(sd_v) and sd_v > 2 * sd_r:
            notlar.append(f"seed std {sd_v:.4f} > 2x ebeveyn {sd_r:.4f}")

        incele, oldur, cokus = [], [], []
        if db > kart["tavan_b"]:
            incele.append(f"db {db:+.4f} > tavan {kart['tavan_b']}")
        if not math.isnan(d5) and d5 > kart["tavan_5"]:
            incele.append(f"d5 {d5:+.4f} > tavan {kart['tavan_5']}")
        if kart["tavan_5b"] is not None and not math.isnan(d5b) and d5b > kart["tavan_5b"]:
            incele.append(f"d5b {d5b:+.4f} > tavan {kart['tavan_5b']}")
        if dauc > 0.020:
            incele.append(f"dAUC {dauc:+.4f} > +0.020")
        if vb_ort > KIRMIZI or vb_max > KIRMIZI:
            incele.append(f"mutlak val_bacc ort {vb_ort:.4f} / max {vb_max:.4f} > {KIRMIZI}")
        if dauc <= -0.010 and k_auc_neg >= k_esik:
            cokus.append(f"dAUC {dauc:+.4f} <= -0.010 ve k_AUC- {k_auc_neg}/{n}")
        if dmel <= -0.025:
            cokus.append(f"dMEL {dmel:+.4f} <= -0.025")
        if db <= 0.005:
            oldur.append(f"db {db:+.4f} <= +0.005")
        if math.isnan(d5):
            oldur.append("d5 hesaplanamadi (20 epoch yok)")
        elif d5 <= 0:
            oldur.append(f"d5 {d5:+.4f} <= 0")
        if cokus:
            oldur.append("AUC COKUSU: " + "; ".join(cokus))
        if not math.isnan(oran) and oran > kart["sure"]:
            oldur.append(f"on-ucus epoch suresi orani {oran:.2f} > {kart['sure']}")
        if kart["tut_5b"]:
            tut = db >= 0.010 and not math.isnan(d5b) and d5b >= 0.0 and k >= k_esik
        else:
            tut = db >= 0.010 and not math.isnan(d5) and d5 >= 0.010 and k >= k_esik
        if protokol:
            karar = "PROTOKOL HATASI (kosum gecersiz)"
        elif n < 3:
            karar = "YETERSIZ SEED"
        elif incele:
            karar = "INCELE"
        elif oldur:
            karar = "OLDUR"
        elif tut:
            karar = "TUT"
        else:
            karar = f"UZAT ({v} s3,s4 vs H05 s3,s4)" if n < 5 else "OLDUR (n>=5, TUT degil)"
        temsil = dauc > 0 and k_auc_pos >= k_esik and D["geri_ayar_bacc"] >= 0.010
        etiket = ["temsil kazanci" if temsil else "karar-siniri/secim kazanci"]
        if v == "h07-cosine-lr":
            kararli = D["en_iyi_eksi_son5"] <= -0.010 and not math.isnan(sd5_v) and sd5_v <= sd5_r
            etiket.append(("kararlilik bulgusu" if kararli else "kararlilik bulgusu YOK")
                          + f" (d(en_iyi-son5) {D['en_iyi_eksi_son5']:+.4f}; son5 std V/R {sd5_v:.4f}/{sd5_r:.4f})")
            etiket.append(f"secilen epoch >=16: {sum(1 for e in ep_dag if e >= 16)}/{n} (beklenen >= 2/3)")
        ep20 = sum(1 for e in ep_dag if e >= 20)
        tetik = protokol + incele + oldur
        Y.kural("kart", v, hip, "karar_mekanik", float("nan"), n,
                f"{karar}; k={k}/{n} (esik {k_esik}); k_AUC-={k_auc_neg} k_AUC+={k_auc_pos}; p(db)={p:.3f}; tetik: {tetik or '-'}; "
                f"etiket: {etiket}; std V/R={sd_v:.4f}/{sd_r:.4f}; en iyi epoch {ep_dag}"
                + (" (>=2 seed ep20: '20 epoch yetersiz' notu)" if ep20 >= 2 else "")
                + (f"; eslesmeyen seed {eslesmeyen}" if eslesmeyen else "") + (f"; kart-ozel UYARI: {notlar}" if notlar else ""))
        Y.ozet.append(("kart", v, hip, karar,
                       f"db={db:+.4f} d5={d5:+.4f} d5b={d5b:+.4f} dAUC={dauc:+.4f} dMEL={dmel:+.4f} dBKL={D['auc_BKL']:+.4f} "
                       f"d_geri={D['geri_ayar_bacc']:+.4f} dLA={dla:+.4f} dECE={D['ece']:+.4f} dDF_rec={D['recall_DF']:+.4f} "
                       f"dDF_NV={D['DF_NV']:+.4f} k={k}/{n} p={p:.3f} onucus_orani={oran:.2f} tam_oran={oran3:.2f}",
                       f"tetik={tetik or '-'}; {etiket}; notlar={notlar or '-'}; runs={ {s: d.name for s, d in var_dir.items()} }"))


# ───────────────────────────── [ablasyon] ─────────────────────────────
def bolum_ablasyon(a, K, KOS, h05, h01, log_pi, Y):
    hip = "H05-abl(a)"
    saglik, notlar = [], []
    basarisiz = [f"{d.name} rc={j.get('rc')}" for d, c, j in KOS if c["varyant"].startswith(ABL) and j.get("rc") != 0]
    if basarisiz:
        notlar.append(f"basarisiz kosumlar: {basarisiz}")
    oran_e, oran_t, oran_not = onucus_oran(K, f"{ABL}-onucus", a.onucus_ref)
    Y.kural("ablasyon", ABL, hip, "onucus_toplam_sure_orani_vs_H05", oran_t, 1, oran_not + " (plasebo kapisi <= 0.8)")
    if not math.isnan(oran_t) and oran_t > 0.8:
        saglik.append(f"on-ucus toplam sure orani {oran_t:.2f} > 0.8 vs {a.onucus_ref} (384 sizmis olabilir)")
    if ABL not in K:
        Y.ozet.append(("ablasyon", ABL, hip, "VERI YOK", oran_not, f"saglik={saglik or '-'}; notlar={notlar or '-'}"))
        return
    kd = {s: tek_sec(L, ABL, s, a.son_kosum) for s, L in K[ABL].items()}
    Km = {s: olc(d, log_pi) for s, d in kd.items()}
    seeds = sorted(set(Km) & set(h05) & set(h01), key=int)
    for s in seeds:
        assert Km[s]["ids"] == h05[s]["ids"] == h01[s]["ids"], f"abl s{s}: val_pred sirasi farkli"
    n = len(seeds)
    for s, m in Km.items():
        rc = m["_rc"]
        ob = rc.get("onbellek_meta") or {}
        if rc.get("img") != 224 or ob.get("kisa_kenar") != 384 or ob.get("boyut_wh") != [512, 384]:
            saglik.append(f"s{s} img={rc.get('img')} onbellek kisa={ob.get('kisa_kenar')} boyut={ob.get('boyut_wh')}")
        if s in h01 and rc.get("split_hash") != h01[s]["_rc"].get("split_hash"):
            saglik.append(f"s{s} split_hash H01'den farkli")
        if not lr_uyum(m["_lr"], "sabit"):
            saglik.append(f"s{s} lr sabit degil")
        es = egitim_sure(m)
        if es and es > 2700:
            notlar.append(f"s{s} egitim_sure_sn {es} > 2700 (SIRALAMA A(a) tam ust)")
    es_k = ort_std([egitim_sure(Km[s]) for s in seeds])[0]
    es_1 = ort_std([egitim_sure(h01[s]) for s in seeds])[0]
    es_5 = ort_std([egitim_sure(h05[s]) for s in seeds])[0]
    o1, o5 = es_k / es_1, es_k / es_5
    Y.kural("ablasyon", ABL, hip, "tam_egitim_sure_orani_vs_H01", o1, n, f"{es_k:.0f}s / {es_1:.0f}s (saglik 0.9-1.6)")
    Y.kural("ablasyon", ABL, hip, "tam_egitim_sure_orani_vs_H05", o5, n, f"{es_k:.0f}s / {es_5:.0f}s (saglik < 0.8)")
    if not (0.9 <= o1 <= 1.6):
        saglik.append(f"tam sure orani vs H01 {o1:.2f} not in [0.9, 1.6]")
    if not (o5 < 0.8):
        saglik.append(f"tam sure orani vs H05 {o5:.2f} >= 0.8")
    vb = ort_std([Km[s]["val_bacc"] for s in seeds])[0]
    if not (0.62 <= vb <= 0.84):
        saglik.append(f"val_bacc ort {vb:.4f} not in [0.62, 0.84]")
    dmet = ["val_bacc", "son5", "auc_makro", "auc_MEL", "auc_BKL", "geri_ayar_bacc", "recall_DF", "DF_NV", "ece"]
    for met in ["val_bacc", "son5", "en_iyi_epoch", "auc_makro", "auc_MEL", "auc_BKL", "geri_ayar_bacc", "ece", "recall_DF", "DF_NV"]:
        Y.ekle("ablasyon", ABL, hip, "K", met, {s: Km[s][met] for s in seeds}, seeds)
        Y.ekle("ablasyon", ABL, hip, "H01", met, {s: h01[s][met] for s in seeds}, seeds, "h01-la-kayip")
        Y.ekle("ablasyon", ABL, hip, "H05", met, {s: h05[s][met] for s in seeds}, seeds, "h05-cozunurluk-384")
    R = {}
    for met in dmet:
        R[("kaynak", met)] = Y.ekle("ablasyon", ABL, hip, "d_kaynak", f"d_kaynak_{met}", {s: Km[s][met] - h01[s][met] for s in seeds},
                                    seeds, "K - H01 (onbellek 256->384, 224 px)")
        R[("coz", met)] = Y.ekle("ablasyon", ABL, hip, "d_coz", f"d_coz_{met}", {s: h05[s][met] - Km[s][met] for s in seeds},
                                 seeds, "H05 - K (--img 224->384, onbellek 384)")
    dk, dc = R[("kaynak", "val_bacc")], R[("coz", "val_bacc")]
    toplam = ort_std([h05[s]["val_bacc"] - h01[s]["val_bacc"] for s in seeds])[0]
    k_coz = sum(1 for s in seeds if h05[s]["val_bacc"] > Km[s]["val_bacc"])
    k_esik = math.ceil(2 * n / 3) if n else 99
    if dc >= 0.010 and k_coz >= k_esik:
        e = "E1 cozunurluk etkisi"
    elif dc <= 0.005 and dk >= 0.010:
        e = "E2 kaynak-ayrintisi etkisi (tur-4 notu: K ucuz ebeveyn adayi; karar tahlilci/sef)"
    else:
        e = "E3 ayristirilamadi" + (" (K s3,s4 kosullu: SIRALAMA butce kapisi)" if n < 5 else "")
    if dc < 0 and k_coz <= n // 3:
        e += "; NOT K > H05: 384 girdi bu onbellekte katkisiz/zararsiz"
    etiket = "GECERSIZ (saglik; -v2)" if saglik else ("YETERSIZ SEED" if n < 3 else e)
    Y.kural("ablasyon", ABL, hip, "etiket_mekanik", float("nan"), n,
            f"{etiket}; d_kaynak {dk:+.4f} + d_coz {dc:+.4f} = H05-H01 {toplam:+.4f}; k_coz {k_coz}/{n} (esik {k_esik}); "
            f"saglik: {saglik or 'tamam'}; notlar: {notlar or '-'} (KARAR URETMEZ)")
    Y.ozet.append(("ablasyon", ABL, hip, etiket,
                   f"d_kaynak={dk:+.4f} d_coz={dc:+.4f} (toplam {toplam:+.4f}) k_coz={k_coz}/{n}; AUC makro kaynak/coz "
                   f"{R[('kaynak', 'auc_makro')]:+.4f}/{R[('coz', 'auc_makro')]:+.4f}; MEL {R[('kaynak', 'auc_MEL')]:+.4f}/"
                   f"{R[('coz', 'auc_MEL')]:+.4f}; BKL {R[('kaynak', 'auc_BKL')]:+.4f}/{R[('coz', 'auc_BKL')]:+.4f}; geri-ayar "
                   f"{R[('kaynak', 'geri_ayar_bacc')]:+.4f}/{R[('coz', 'geri_ayar_bacc')]:+.4f}; sure vs H01/H05 {o1:.2f}/{o5:.2f}; "
                   f"on-ucus toplam orani {oran_t:.2f}",
                   f"saglik={saglik or 'tamam'}; notlar={notlar or '-'}; runs={ {s: d.name for s, d in kd.items()} }"))


# ───────────────────────────── [guc] ─────────────────────────────
def bolum_guc(a, h05, h01, Y):
    seeds = sorted(set(h05) & set(h01), key=int)
    for s in seeds:
        assert h05[s]["ids"] == h01[s]["ids"]
    n = len(seeds)
    for met in ("val_bacc", "son5", "auc_makro", "auc_MEL", "auc_BKL", "geri_ayar_bacc"):
        Y.ekle("guc", "h05-cozunurluk-384", "H05", "varyant", met, {s: h05[s][met] for s in seeds}, seeds)
        Y.ekle("guc", "h05-cozunurluk-384", "H05", "referans", met, {s: h01[s][met] for s in seeds}, seeds, "h01-la-kayip")
        Y.ekle("guc", "h05-cozunurluk-384", "H05", "delta", f"d_{met}", {s: h05[s][met] - h01[s][met] for s in seeds}, seeds,
               "H05 - H01 (n=5 guc etiketi; karar degistirmez)")
    fk = [h05[s]["val_bacc"] - h01[s]["val_bacc"] for s in seeds]
    db5 = ort_std(fk)[0]
    k = sum(1 for x in fk if x > 0)
    p = p_eslestirilmis(fk)
    if n < 5:
        et = f"EKSIK (n={n}<5; tur3b bekleniyor)"
    elif db5 >= 0.010 and k >= 4:
        et = "n=5'te tutarli"
    elif db5 >= 0.010:
        et = "TANIMSIZ BANT (db5 >= +1.0 ama k < 4/5) — tahlilciye"
    elif db5 > 0.005:
        et = "kucuk etki"
    else:
        et = "n=5'te dogrulanmadi"
    Y.kural("guc", "h05-cozunurluk-384", "H05", "guc_etiketi", db5, n, f"{et}; db={db5:+.4f} k={k}/{n} p={p:.3f} (duzeltmesiz)")
    Y.ozet.append(("guc", "h05 vs h01", "H05", et, f"db{n}={db5:+.4f} k={k}/{n} p={p:.3f} seeds={seeds}",
                   f"H05 runs={ {s: h05[s]['_dir'].name for s in seeds} }; H01 runs={ {s: h01[s]['_dir'].name for s in seeds} }"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=".")
    ap.add_argument("--bolum", nargs="+", default=["kart", "ablasyon", "guc"], choices=["kart", "ablasyon", "guc"])
    ap.add_argument("--varyant", nargs="+", default=list(KART))
    ap.add_argument("--referans", default="h05-cozunurluk-384")
    ap.add_argument("--onucus-ref", default=ONUCUS_REF)
    ap.add_argument("--cikti", default="sonuclar/tur3-ikincil.csv")
    ap.add_argument("--son-kosum", action="store_true", help="ayni seed'de birden fazla kosum varsa en yenisini al")
    a = ap.parse_args()
    import numpy as np

    kok = Path(a.kok).resolve()
    with open(kok / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        lab = [int(r["label_idx"]) for r in csv.DictReader(f)]
    n_c = np.array([lab.count(k) for k in range(len(SINIF))], float)
    log_pi = np.log(n_c / n_c.sum())
    KOS = T2.tum_kosumlar(kok)
    K = T2.basarili(KOS)
    h05 = ref_kume(K, "h05-cozunurluk-384", H05_SABIT, a.son_kosum, log_pi)
    h01 = ref_kume(K, "h01-la-kayip", H01_SABIT, a.son_kosum, log_pi)
    ref = h05 if a.referans == "h05-cozunurluk-384" else ref_kume(K, a.referans, {}, a.son_kosum, log_pi)
    ga = ort_std([h05[s]["geri_ayar_bacc"] for s in H05_SABIT])[0]
    if abs(ga - H05_GERI_AYAR_KART) > 5e-4:
        print(f"UYARI: H05 geri-ayar BAcc ort {ga:.4f} != kart {H05_GERI_AYAR_KART}")
    print(f"[tur3-ikincil] referans {a.referans}: { {s: m['_dir'].name for s, m in sorted(ref.items())} }; "
          f"H05 geri-ayar ort (s0-2) {ga:.4f} (kart {H05_GERI_AYAR_KART}); H01 seed'ler {sorted(h01, key=int)}")
    Y = Yazici()
    if "kart" in a.bolum:
        bolum_kart(a, K, KOS, ref, log_pi, Y)
    if "ablasyon" in a.bolum:
        bolum_ablasyon(a, K, KOS, h05, h01, log_pi, Y)
    if "guc" in a.bolum:
        bolum_guc(a, h05, h01, Y)
    out = Path(a.cikti)
    out = out if out.is_absolute() else kok / out
    Y.yaz(out)
    print("\n| bolum | varyant | kart | karar/etiket (mekanik) | olcum | ayrinti |\n|---|---|---|---|---|---|")
    for o in Y.ozet:
        print("| " + " | ".join(str(x) for x in o) + " |")
    print(f"\n[tur3-ikincil] yazildi: {out} ({len(Y.satirlar)} satir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
