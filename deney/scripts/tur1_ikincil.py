#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur1_ikincil.py — K4 tur 1 (H01/H02/H03) ikincil analizleri ve ON-KAYITLI karar kuralinin mekanik degerlendirmesi.
Yeni egitim YOK. Karar ONERISI degil, kartlarin kuralini betikle uygular; nihai karar deney-tahlilci'nindir.

Okur (yalniz): runs/*/{gecmis.csv, val_pred.csv} + run kimligi/damga icin runs/*/{config.json, .done}
               + data/splits/train.csv (pi). test.csv ve metrics.json'daki test anahtarlarina DOKUNMAZ.

Her varyant V (asama-3 damgali koşumlari, rc=0) ve referans R (varsayilan `baseline`) icin, eslestirilmis seed'lerde:
  val_bacc        en iyi epoch BAcc (val_pred.csv tahmin_idx'ten; gecmis.csv max ile capraz denetlenir)
  son5            gecmis.csv son 5 epoch (20 ep'te 16–20) val_bacc ortalamasi
  ep6_10          gecmis.csv epoch 6–10 val_bacc ortalamasi (H02 Byrd–Lipton sonum testi)
  dLA             V − LA_ref; LA_ref = R'nin val_pred'i + post-hoc log-onsel cikarimi (tau=1, taban 5e-7),
                  s0/s1/s2 icin kartlardaki sabitlerle (0.739649/0.752417/0.756949) eslesmesi DENETLENIR
  geri_ayar_bacc  argmax(log p + log pi) BAcc (temsil degisti mi?)
  auc_makro, acc, nll, recall_<c>, kacis_NV (sum_{c!=NV} CM[c,NV]/n_c/K*100), nll_min_epoch, seed std
Kural (kartlar H01–H03 "Oldurme kurali", SIRALAMA "ortak karar protokolu"):
  INCELE: db > tavan_V veya d5 > tavan_V veya mutlak val_bacc (ort veya herhangi seed) > 0.84
  OLDUR : db <= +0.005 veya d5 <= 0 veya on-ucus epoch_sure_ort > 2x baseline-onucus
          [H03 ek: NV recall ort < 0.75 ve db < +0.010]
  TUT   : db >= +0.010 ve d5 >= +0.010 ve k >= ceil(2n/3) (n=3 -> k>=2), INCELE degilse
  UZAT  : diger (n=3'te) -> seed 3,4; n>=5'te TUT degilse OLDUR
  Etiket: "egitim-zamani katki" yalniz dLA >= +0.010 ve dLA>0 seed sayisi >= ceil(2n/3)

Kullanim (WS kokunden):
  python scripts/tur1_ikincil.py                                   # uc kart, sonuclar/tur1-ikincil.csv
  python scripts/tur1_ikincil.py --varyant baseline --cikti sonuclar/tur1-ikincil-ozdenetim.csv   # oz-denetim
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SINIF = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
NV = 1
TABAN = 5e-7
LA_REF_SABIT = {"0": 0.739649, "1": 0.752417, "2": 0.756949}  # sonuclar/hata-kirilim.csv satir 219
KART = {
    "h01-la-kayip": {"hipotez": "H01", "tavan": 0.060, "nv_kural": False},
    "h02-tersfrekans-ce": {"hipotez": "H02", "tavan": 0.080, "nv_kural": False},
    "h03-dengeli-ornekleme": {"hipotez": "H03", "tavan": 0.070, "nv_kural": True},
}
KIRMIZI = 0.84


def oku_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def kosumlar(kok: Path):
    """varyant -> seed -> [run klasoru] (yalniz damgali rc=0)."""
    out = defaultdict(lambda: defaultdict(list))
    for d in sorted((kok / "runs").glob("*/")):
        c, j = oku_json(d / "config.json"), oku_json(d / ".done")
        if not c or not j or j.get("rc") != 0:
            continue
        out[c["varyant"]][str(c["seed"])].append(d)
    return out


def tek_sec(liste, ad, seed, son):
    if len(liste) > 1 and not son:
        raise SystemExit(f"HATA: {ad} seed {seed} icin {len(liste)} damgali kosum: {[p.name for p in liste]} "
                         f"(--son-kosum ile en yenisi secilir)")
    return sorted(liste)[-1]


def gecmis_oku(d: Path):
    with open(d / "gecmis.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: float(v) for k, v in r.items()} for r in rows]


def val_pred_oku(d: Path):
    import numpy as np
    with open(d / "val_pred.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["gercek_idx"]) for r in rows])
    t = np.array([int(r["tahmin_idx"]) for r in rows])
    p = np.array([[float(r[f"p_{c}"]) for c in SINIF] for r in rows])
    ids = [r["image_id"] for r in rows]
    return ids, y, t, p


def bacc(y, t):
    import numpy as np
    return float(np.mean([(t[y == k] == k).mean() for k in range(len(SINIF)) if (y == k).any()]))


def olcumler(d: Path, log_pi):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    ids, y, t, p = val_pred_oku(d)
    g = gecmis_oku(d)
    vb = [r["val_bacc"] for r in g]
    lp = np.log(np.clip(p, TABAN, None))
    m = {"ids": ids, "y": y}
    m["val_bacc"] = bacc(y, t)
    m["argmax_uyum"] = float((p.argmax(1) == t).mean())
    m["gecmis_max"] = max(vb)
    m["n_epoch"] = len(g)
    m["son5"] = float(np.mean(vb[-5:])) if len(vb) >= 20 else float("nan")
    m["ep6_10"] = float(np.mean(vb[5:10])) if len(vb) >= 10 else float("nan")
    m["geri_ayar_bacc"] = bacc(y, (lp + log_pi[None, :]).argmax(1))
    m["posthoc_la_bacc"] = bacc(y, (lp - log_pi[None, :]).argmax(1))
    m["acc"] = float((t == y).mean())
    m["nll"] = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    m["auc_makro"] = float(np.mean([roc_auc_score((y == k).astype(int), p[:, k]) for k in range(len(SINIF))
                                    if 0 < (y == k).sum() < len(y)]))
    for k, c in enumerate(SINIF):
        m[f"recall_{c}"] = float((t[y == k] == k).mean()) if (y == k).any() else float("nan")
    m["kacis_NV"] = float(sum(((t[y == k] == NV).mean()) for k in range(len(SINIF)) if k != NV and (y == k).any())
                          / len(SINIF) * 100)
    m["nll_min_epoch"] = float(min(g, key=lambda r: r["val_nll"])["epoch"])
    m["epoch_sure_ort"] = float(np.mean([r["epoch_sure_sn"] for r in g]))
    return m


def ort_std(v):
    import numpy as np
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return float("nan"), float("nan"), 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")), len(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=".")
    ap.add_argument("--varyant", nargs="+", default=list(KART))
    ap.add_argument("--referans", default="baseline")
    ap.add_argument("--onucus-ref", default="baseline-onucus")
    ap.add_argument("--tavan", type=float, default=None, help="KART disi varyant icin tavan (oz-denetim)")
    ap.add_argument("--cikti", default="sonuclar/tur1-ikincil.csv")
    ap.add_argument("--son-kosum", action="store_true", help="ayni seed'de birden fazla kosum varsa en yenisini al")
    a = ap.parse_args()
    import numpy as np

    kok = Path(a.kok).resolve()
    with open(kok / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        lab = [int(r["label_idx"]) for r in csv.DictReader(f)]
    n_c = np.array([lab.count(k) for k in range(len(SINIF))], float)
    log_pi = np.log(n_c / n_c.sum())
    K = kosumlar(kok)

    if a.referans not in K:
        raise SystemExit(f"HATA: referans '{a.referans}' icin damgali kosum yok")
    ref = {s: olcumler(tek_sec(L, a.referans, s, a.son_kosum), log_pi) for s, L in K[a.referans].items()}
    ref_dir = {s: tek_sec(L, a.referans, s, a.son_kosum).name for s, L in K[a.referans].items()}
    la_ref = {s: m["posthoc_la_bacc"] for s, m in ref.items()}
    for s, v in LA_REF_SABIT.items():
        if s in la_ref and abs(la_ref[s] - v) > 1e-5:
            raise SystemExit(f"HATA: LA_ref s{s} yeniden hesap {la_ref[s]:.6f} != kart sabiti {v} "
                             f"(taban/pi/val_pred degismis?)")
    print(f"[tur1-ikincil] referans {a.referans}: {ref_dir}; LA_ref (yeniden hesap, kart sabitleriyle eslesti) = "
          f"{ {s: round(v, 6) for s, v in sorted(la_ref.items())} }")

    satirlar = []
    ozet = []
    for v in a.varyant:
        kart = KART.get(v, {"hipotez": "-", "tavan": a.tavan if a.tavan is not None else 0.06, "nv_kural": False})
        if v not in K:
            print(f"[tur1-ikincil] {v}: damgali kosum yok — atlandi")
            ozet.append((v, kart["hipotez"], "VERI YOK", "", ""))
            continue
        var = {s: olcumler(tek_sec(L, v, s, a.son_kosum), log_pi) for s, L in K[v].items()}
        var_dir = {s: tek_sec(L, v, s, a.son_kosum).name for s, L in K[v].items()}
        seeds = sorted(set(var) & set(ref), key=int)
        eslesmeyen = sorted(set(var) ^ set(ref), key=int)
        for s in seeds:
            assert var[s]["ids"] == ref[s]["ids"], f"{v} s{s}: val_pred sirasi referansla ayni degil"
            for kim, m in (("V", var[s]), ("R", ref[s])):
                if abs(m["val_bacc"] - m["gecmis_max"]) > 1e-4:
                    print(f"UYARI: {kim} s{s} val_pred BAcc {m['val_bacc']:.5f} != gecmis max {m['gecmis_max']:.5f}")
                if m["argmax_uyum"] < 0.995:
                    print(f"UYARI: {kim} s{s} argmax(p)=tahmin_idx orani {m['argmax_uyum']:.4f}")
        n = len(seeds)

        def ekle(grup, metrik, degerler, not_=""):
            o, sd, nn = ort_std([degerler.get(s) for s in seeds])
            r = {"varyant": v, "hipotez": kart["hipotez"], "grup": grup, "metrik": metrik, "ort": o, "std": sd,
                 "n": nn, "not": not_}
            for s in seeds:
                r[f"s{s}"] = degerler.get(s)
            satirlar.append(r)
            return o

        for met in ["val_bacc", "son5", "ep6_10", "geri_ayar_bacc", "posthoc_la_bacc", "auc_makro", "acc", "nll",
                    "kacis_NV", "nll_min_epoch"] + [f"recall_{c}" for c in SINIF]:
            ekle("varyant", met, {s: var[s][met] for s in seeds})
            ekle("referans", met, {s: ref[s][met] for s in seeds}, a.referans)
        db = ekle("delta", "d_val_bacc", {s: var[s]["val_bacc"] - ref[s]["val_bacc"] for s in seeds})
        d5 = ekle("delta", "d_son5", {s: var[s]["son5"] - ref[s]["son5"] for s in seeds})
        d610 = ekle("delta", "d_ep6_10", {s: var[s]["ep6_10"] - ref[s]["ep6_10"] for s in seeds})
        ekle("delta", "sonum_d6_10_eksi_d5", {s: (var[s]["ep6_10"] - ref[s]["ep6_10"]) - (var[s]["son5"] - ref[s]["son5"])
                                              for s in seeds}, "H02 Byrd-Lipton: >=0.01 -> sonum raporlanir")
        dla = ekle("delta", "d_LA", {s: var[s]["val_bacc"] - la_ref[s] for s in seeds}, "V - (referans + post-hoc LA tau=1)")
        ekle("delta", "d_geri_ayar_vs_ref_bacc", {s: var[s]["geri_ayar_bacc"] - ref[s]["val_bacc"] for s in seeds},
             "argmax(log p + log pi) - referans val_bacc")
        ekle("delta", "d_auc_makro", {s: var[s]["auc_makro"] - ref[s]["auc_makro"] for s in seeds})
        ekle("delta", "d_acc", {s: var[s]["acc"] - ref[s]["acc"] for s in seeds})
        ekle("delta", "d_kacis_NV", {s: var[s]["kacis_NV"] - ref[s]["kacis_NV"] for s in seeds}, "puan")
        k = sum(1 for s in seeds if var[s]["val_bacc"] > ref[s]["val_bacc"])
        k_la = sum(1 for s in seeds if var[s]["val_bacc"] > la_ref[s])
        k_esik = math.ceil(2 * n / 3) if n else 99
        vb_ort = float(np.mean([var[s]["val_bacc"] for s in seeds])) if seeds else float("nan")
        vb_max = max([var[s]["val_bacc"] for s in seeds], default=float("nan"))
        sd_v = ort_std([var[s]["val_bacc"] for s in seeds])[1]
        sd_r = ort_std([ref[s]["val_bacc"] for s in seeds])[1]
        nv_ort = float(np.mean([var[s]["recall_NV"] for s in seeds])) if seeds else float("nan")

        # on-ucus sure orani
        vo = f"{v}-onucus"
        oran = float("nan"); oran_not = "on-ucus kosumu yok"
        if vo in K and a.onucus_ref in K:
            vdirs = [d for L in K[vo].values() for d in L]
            kuyruklar = {(oku_json(d / "config.json") or {}).get("kuyruk") for d in vdirs}
            rdirs_tum = [d for L in K[a.onucus_ref].values() for d in L]
            rdirs = [d for d in rdirs_tum if (oku_json(d / "config.json") or {}).get("kuyruk") in kuyruklar] or rdirs_tum
            ve = np.mean([np.mean([r["epoch_sure_sn"] for r in gecmis_oku(d)]) for d in vdirs])
            re_ = np.mean([np.mean([r["epoch_sure_sn"] for r in gecmis_oku(d)]) for d in rdirs])
            oran = float(ve / re_)
            oran_not = f"{vo} {ve:.1f}s / {a.onucus_ref} {re_:.1f}s (n={len(vdirs)}/{len(rdirs)})"
        satirlar.append({"varyant": v, "hipotez": kart["hipotez"], "grup": "kural", "metrik": "onucus_epoch_sure_orani",
                         "ort": oran, "std": float("nan"), "n": 1, "not": oran_not})

        # kural
        tetik = []
        incele = []
        if db > kart["tavan"]:
            incele.append(f"db {db:+.4f} > tavan {kart['tavan']}")
        if not math.isnan(d5) and d5 > kart["tavan"]:
            incele.append(f"d5 {d5:+.4f} > tavan {kart['tavan']}")
        if vb_ort > KIRMIZI or vb_max > KIRMIZI:
            incele.append(f"mutlak val_bacc ort {vb_ort:.4f} / max {vb_max:.4f} > {KIRMIZI}")
        oldur = []
        if db <= 0.005:
            oldur.append(f"db {db:+.4f} <= +0.005")
        if math.isnan(d5):
            oldur.append("d5 hesaplanamadi (20 epoch yok)")
        elif d5 <= 0:
            oldur.append(f"d5 {d5:+.4f} <= 0")
        if not math.isnan(oran) and oran > 2.0:
            oldur.append(f"on-ucus epoch suresi orani {oran:.2f} > 2")
        if kart["nv_kural"] and nv_ort < 0.75 and db < 0.010:
            oldur.append(f"NV recall ort {nv_ort:.3f} < 0.75 ve db < +0.010")
        tut = (db >= 0.010 and not math.isnan(d5) and d5 >= 0.010 and k >= k_esik)
        if n < 3:
            karar = "YETERSIZ SEED"
        elif incele:
            karar = "INCELE"
        elif oldur:
            karar = "OLDUR"
        elif tut:
            karar = "TUT"
        else:
            karar = "UZAT (seed 3,4)" if n < 5 else "OLDUR (n>=5, TUT degil)"
        tetik = incele + oldur
        katki = (not math.isnan(dla)) and dla >= 0.010 and k_la >= k_esik
        etiket = "egitim-zamani katki" if katki else "post-hoc esik kaymasina esdeger/altinda"
        satirlar.append({"varyant": v, "hipotez": kart["hipotez"], "grup": "kural", "metrik": "karar_mekanik",
                         "ort": float("nan"), "std": float("nan"), "n": n,
                         "not": f"{karar}; k={k}/{n} (esik {k_esik}); tetik: {tetik or '-'}; LA-etiket: {etiket} "
                                f"(k_LA={k_la}); std V/R={sd_v:.4f}/{sd_r:.4f}"
                                + (" (>2x, raporlanir)" if sd_r and not math.isnan(sd_v) and sd_v > 2 * sd_r else "")
                                + (f"; eslesmeyen seed {eslesmeyen}" if eslesmeyen else "")})
        ozet.append((v, kart["hipotez"], karar, f"db={db:+.4f} d5={d5:+.4f} d6_10={d610:+.4f} dLA={dla:+.4f} k={k}/{n} "
                     f"onucus_orani={oran:.2f}", f"tetik={tetik or '-'}; {etiket}; runs={var_dir}"))

    out = Path(a.cikti)
    out = out if out.is_absolute() else kok / out
    out.parent.mkdir(parents=True, exist_ok=True)
    sut = ["varyant", "hipotez", "grup", "metrik", "ort", "std", "n"] + \
          sorted({k for r in satirlar for k in r if k.startswith("s") and k[1:].isdigit()}, key=lambda x: int(x[1:])) + ["not"]
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sut, extrasaction="ignore")
        w.writeheader()
        for r in satirlar:
            w.writerow({k: (f"{x:.6f}" if isinstance(x, float) and not math.isnan(x) else ("" if isinstance(x, float) else x))
                        for k, x in r.items()})
    print("\n| varyant | kart | karar (mekanik) | olcum | ayrinti |\n|---|---|---|---|---|")
    for o in ozet:
        print("| " + " | ".join(str(x) for x in o) + " |")
    print(f"\n[tur1-ikincil] yazildi: {out} ({len(satirlar)} satir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
