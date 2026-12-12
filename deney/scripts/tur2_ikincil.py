#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur2_ikincil.py — K4 tur 2 (H04/H05/H06; ebeveyn H01 `h01-la-kayip`) ikincil analizleri ve ON-KAYITLI karar
kuralinin mekanik degerlendirmesi (tur1_ikincil.py mantigi, ebeveyn parametreli). Yeni egitim YOK. Karar ONERISI
degil, kartlarin kuralini betikle uygular; nihai karar deney-tahlilci'nindir.

Okur (yalniz): runs/*/{gecmis.csv, val_pred.csv, config.json, .done, stdout.log, bellek_meta.json}
               + data/splits/train.csv (pi). test.csv ve test anahtarlarina DOKUNMAZ.

Referans R = H01 tam kosumlari (varsayilan sabit: 20261202-115232 / -121201 / -123126 _h01-la-kayip_s0/1/2; UZAT'ta
`h01-la-kayip` varyantinin s3,s4 kosumlari da eklenir). Her varyant V icin eslestirilmis seed'lerde:
  val_bacc          en iyi epoch BAcc (val_pred.csv; gecmis.csv max ile capraz denetlenir)
  son5              gecmis.csv son 5 epoch (16-20) val_bacc ort.;  en_iyi_eksi_son5
  auc_makro, auc_<c> (MEL, BKL, NV, DF, BCC, AKIEC, VASC)  — val_pred olasiliklarindan
  geri_ayar_bacc    argmax(log p + log pi) BAcc (onsel geri eklenir; H01 ort 0.6542 kartla eslesmesi denetlenir)
  dLA               V - LA_ref[s]; LA_ref = baseline + post-hoc LA tau=1 (0.739649 / 0.752417 / 0.756949; baseline
                    kosumlari varsa yeniden hesaplanip denetlenir) — bilgi satiri
  acc, nll, ece, recall_<c>, nll_min_epoch, en_iyi_epoch, train_loss_son
Kural (kartlar H04/H05/H06 "Oldurme kurali", SIRALAMA tur 2 "ortak karar protokolu"):
  INCELE: db > tavan_V veya d5 > tavan_V veya dAUC_makro > +0.020 veya mutlak val_bacc (ort/herhangi) > 0.84
  OLDUR : db <= +0.005 veya d5 <= 0 veya AUC COKUSU [(dAUC <= -0.010 ve k_AUC- >= ceil(2n/3)) veya dMEL <= -0.025]
          veya on-ucus epoch_sure_ort orani > sure_V (H04/H06 2.0, H05 4.0; ref `ebeveyn-h01-onucus`, ayni kuyruk)
          veya (H05) CUDA OOM (duman/on-ucus/tam)
  TUT   : db >= +0.010 ve d5 >= +0.010 ve k >= ceil(2n/3), INCELE ve AUC cokusu yoksa
  UZAT  : diger (n<5) -> varyanta ve H01'e seed 3,4; n>=5'te TUT degilse OLDUR
  Iddia etiketi: "temsil kazanci" yalniz dAUC_makro > 0 ve k_AUC+ >= ceil(2n/3) ve d_geri_ayar >= +0.010;
                 aksi halde "karar-siniri/secim kazanci"
  Kart-ozel kuyruk degerleri (paylasilan kapida en genis deger kullanildi — kuyruk/tur2.beklenti.json TEKNIK NOT 2):
  on-ucus toplam sure orani taslak (H04/H06 1.5, H05 3.5), egitim_sure_sn ust (duman/on-ucus/tam), asama-3 sure orani
  ve tavan vs H01 -> 'kural' satirlarinda raporlanir (UYARI; karar degistirmez, oldurme kurali yukarida).
  Protokol: onbellek_kisa_kenar H05 soyunda 384, digerlerinde 256 olmali (aksi halde PROTOKOL HATASI).

Kullanim (WS kokunden):
  python scripts/tur2_ikincil.py                                         # uc kart -> sonuclar/tur2-ikincil.csv
  python scripts/tur2_ikincil.py --varyant h01-la-kayip --onucus-ref h01-la-kayip-onucus --tavan 0.04 \
         --cikti sonuclar/tur2-ikincil-ozdenetim.csv                     # oz-denetim (H01'e karsi H01 -> d=0)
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
TABAN = 5e-7
LA_REF_SABIT = {"0": 0.739649, "1": 0.752417, "2": 0.756949}  # sonuclar/hata-kirilim.csv satir 219 (tur1)
H01_GERI_AYAR_KART = 0.6542
REF_SABIT = {"0": "20261202-115232_h01-la-kayip_s0", "1": "20261202-121201_h01-la-kayip_s1",
             "2": "20261202-123126_h01-la-kayip_s2"}
KIRMIZI = 0.84
# kart degerleri: tavan (INCELE), oldurme sure orani (on-ucus epoch), beklenti taslagi toplam sure orani (asama 2),
# egitim_sure_sn ust (asama 1/2/3), asama-3 sure orani vs H01, onbellek kisa kenari
KART = {
    "h04-randaugment": {"hipotez": "H04", "tavan": 0.040, "sure": 2.0, "taslak_oran2": 1.5,
                        "sure_ust": {1: 900, 2: 1500, 3: 3600}, "oran3": 1.5, "onbellek": 256, "oom_kural": False},
    "h05-cozunurluk-384": {"hipotez": "H05", "tavan": 0.050, "sure": 4.0, "taslak_oran2": 3.5,
                           "sure_ust": {1: 1800, 2: 3000, 3: 5400}, "oran3": 3.5, "onbellek": 384, "oom_kural": True},
    "h06-renk-sog": {"hipotez": "H06", "tavan": 0.040, "sure": 2.0, "taslak_oran2": 1.5,
                     "sure_ust": {1: 900, 2: 1500, 3: 3600}, "oran3": 1.5, "onbellek": 256, "oom_kural": False},
}
SON_EK = {1: "-duman", 2: "-onucus", 3: ""}


def oku_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def tum_kosumlar(kok: Path):
    """[(dir, config, done)] — damgali olanlar (rc fark etmeksizin)."""
    out = []
    for d in sorted((kok / "runs").glob("*/")):
        c, j = oku_json(d / "config.json"), oku_json(d / ".done")
        if c and j:
            out.append((d, c, j))
    return out


def basarili(kos):
    out = defaultdict(lambda: defaultdict(list))
    for d, c, j in kos:
        if j.get("rc") == 0:
            out[c["varyant"]][str(c["seed"])].append(d)
    return out


def tek_sec(liste, ad, seed, son):
    if len(liste) > 1 and not son:
        raise SystemExit(f"HATA: {ad} seed {seed} icin {len(liste)} damgali kosum: {[p.name for p in liste]} "
                         f"(--son-kosum ile en yenisi secilir)")
    return sorted(liste)[-1]


def gecmis_oku(d: Path):
    with open(d / "gecmis.csv", encoding="utf-8", newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def val_pred_oku(d: Path):
    import numpy as np
    with open(d / "val_pred.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["gercek_idx"]) for r in rows])
    t = np.array([int(r["tahmin_idx"]) for r in rows])
    p = np.array([[float(r[f"p_{c}"]) for c in SINIF] for r in rows])
    return [r["image_id"] for r in rows], y, t, p


def bacc(y, t):
    import numpy as np
    return float(np.mean([(t[y == k] == k).mean() for k in range(len(SINIF)) if (y == k).any()]))


def ece(y, p):
    import numpy as np
    guven, tah = p.max(1), p.argmax(1)
    dogru = (tah == y).astype(float)
    kenar = np.linspace(0, 1, 16)
    e = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        s = (guven > a) & (guven <= b)
        if s.any():
            e += s.mean() * abs(dogru[s].mean() - guven[s].mean())
    return float(e)


def olcumler(d: Path, log_pi):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    ids, y, t, p = val_pred_oku(d)
    g = gecmis_oku(d)
    vb = [r["val_bacc"] for r in g]
    lp = np.log(np.clip(p, TABAN, None))
    m = {"ids": ids}
    m["val_bacc"] = bacc(y, t)
    m["argmax_uyum"] = float((p.argmax(1) == t).mean())
    m["gecmis_max"] = max(vb)
    m["son5"] = float(np.mean(vb[-5:])) if len(vb) >= 20 else float("nan")
    m["en_iyi_eksi_son5"] = m["val_bacc"] - m["son5"]
    m["en_iyi_epoch"] = float(int(max(g, key=lambda r: (r["val_bacc"], -r["epoch"]))["epoch"]))
    m["geri_ayar_bacc"] = bacc(y, (lp + log_pi[None, :]).argmax(1))
    m["posthoc_la_bacc"] = bacc(y, (lp - log_pi[None, :]).argmax(1))
    m["acc"] = float((t == y).mean())
    m["nll"] = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    m["ece"] = ece(y, p)
    aucs = {}
    for k, c in enumerate(SINIF):
        aucs[c] = float(roc_auc_score((y == k).astype(int), p[:, k])) if 0 < (y == k).sum() < len(y) else float("nan")
        m[f"auc_{c}"] = aucs[c]
        m[f"recall_{c}"] = float((t[y == k] == k).mean()) if (y == k).any() else float("nan")
    m["auc_makro"] = float(np.nanmean(list(aucs.values())))
    m["nll_min_epoch"] = float(min(g, key=lambda r: r["val_nll"])["epoch"])
    m["train_loss_son"] = g[-1]["train_loss"]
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
    ap.add_argument("--referans", default="h01-la-kayip")
    ap.add_argument("--onucus-ref", default="ebeveyn-h01-onucus")
    ap.add_argument("--tavan", type=float, default=None, help="KART disi varyant icin tavan (oz-denetim)")
    ap.add_argument("--sure-esik", type=float, default=2.0, help="KART disi varyant icin on-ucus sure orani esigi")
    ap.add_argument("--cikti", default="sonuclar/tur2-ikincil.csv")
    ap.add_argument("--son-kosum", action="store_true", help="ayni seed'de birden fazla kosum varsa en yenisini al")
    a = ap.parse_args()
    import numpy as np

    kok = Path(a.kok).resolve()
    with open(kok / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        lab = [int(r["label_idx"]) for r in csv.DictReader(f)]
    n_c = np.array([lab.count(k) for k in range(len(SINIF))], float)
    log_pi = np.log(n_c / n_c.sum())
    KOS = tum_kosumlar(kok)
    K = basarili(KOS)

    # ── referans: H01 tam kosumlari (sabit id'ler) + varsa ek seed'ler ──
    if a.referans not in K:
        raise SystemExit(f"HATA: referans '{a.referans}' icin damgali kosum yok")
    ref_dir = {}
    for s, L in K[a.referans].items():
        sabit = [d for d in L if a.referans == "h01-la-kayip" and d.name == REF_SABIT.get(s)]
        ref_dir[s] = sabit[0] if sabit else tek_sec(L, a.referans, s, a.son_kosum)
    if a.referans == "h01-la-kayip":
        eksik = [i for s, i in REF_SABIT.items() if s not in ref_dir or ref_dir[s].name != i]
        if eksik:
            raise SystemExit(f"HATA: H01 referans kosumlari bulunamadi/damgasiz: {eksik}")
    ref = {s: olcumler(d, log_pi) for s, d in ref_dir.items()}
    ga = ort_std([ref[s]["geri_ayar_bacc"] for s in REF_SABIT if s in ref])[0]
    if a.referans == "h01-la-kayip" and abs(ga - H01_GERI_AYAR_KART) > 5e-4:
        print(f"UYARI: H01 geri-ayar BAcc ort {ga:.4f} != kart {H01_GERI_AYAR_KART}")
    # LA_ref: baseline kosumlari varsa yeniden hesapla ve sabitlerle eslestir
    la_ref = dict(LA_REF_SABIT)
    la_not = "kart sabitleri (baseline kosumlari yok)"
    if "baseline" in K:
        for s, v in LA_REF_SABIT.items():
            if s in K["baseline"]:
                yh = olcumler(tek_sec(K["baseline"][s], "baseline", s, True), log_pi)["posthoc_la_bacc"]
                if abs(yh - v) > 1e-5:
                    raise SystemExit(f"HATA: LA_ref s{s} yeniden hesap {yh:.6f} != sabit {v}")
        la_not = "baseline val_pred'den yeniden hesaplandi, sabitlerle eslesti"
    print(f"[tur2-ikincil] referans {a.referans}: { {s: d.name for s, d in sorted(ref_dir.items())} }; "
          f"H01 geri-ayar ort {ga:.4f} (kart {H01_GERI_AYAR_KART}); LA_ref: {la_not}")

    satirlar, ozet = [], []
    for v in a.varyant:
        kart = KART.get(v, {"hipotez": "-", "tavan": a.tavan if a.tavan is not None else 0.04, "sure": a.sure_esik,
                            "taslak_oran2": None, "sure_ust": {}, "oran3": None, "onbellek": None, "oom_kural": False})
        notlar = []  # kart-ozel UYARI'lar (karar degistirmez)
        protokol = []

        # OOM / basarisiz kosumlar (tum asamalar)
        oom = []
        for d, c, j in KOS:
            if c["varyant"] in (v + "-duman", v + "-onucus", v) and j.get("rc") != 0:
                log = (d / "stdout.log").read_text(encoding="utf-8", errors="replace") if (d / "stdout.log").exists() else ""
                bm = oku_json(d / "bellek_meta.json") or {}
                ise = "OutOfMemory" in log or "out of memory" in log or bm.get("oom")
                (oom if ise else notlar).append(f"{d.name} rc={j.get('rc')}" + (" OOM" if ise else ""))

        # kart-ozel sure ve onbellek denetimleri (tum basarili asamalar)
        for asama in (1, 2, 3):
            ad = v + SON_EK[asama]
            for s, L in K.get(ad, {}).items():
                for d in L:
                    m = (oku_json(d / ".done") or {}).get("metrics") or {}
                    ust = kart["sure_ust"].get(asama)
                    if ust and m.get("egitim_sure_sn", 0) > ust:
                        notlar.append(f"{d.name} egitim_sure_sn {m.get('egitim_sure_sn')} > kart {ust}")
                    if kart["onbellek"] and m.get("onbellek_kisa_kenar") != kart["onbellek"]:
                        protokol.append(f"{d.name} onbellek_kisa_kenar {m.get('onbellek_kisa_kenar')} != {kart['onbellek']}")

        if v not in K:
            print(f"[tur2-ikincil] {v}: damgali tam kosum yok — atlandi")
            ozet.append((v, kart["hipotez"], "VERI YOK" + (" (OOM: " + ", ".join(oom) + ")" if oom else ""), "",
                         f"notlar={notlar or '-'}"))
            continue
        var_dir = {s: tek_sec(L, v, s, a.son_kosum) for s, L in K[v].items()}
        var = {s: olcumler(d, log_pi) for s, d in var_dir.items()}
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

        metr = ["val_bacc", "son5", "en_iyi_eksi_son5", "en_iyi_epoch", "geri_ayar_bacc", "auc_makro"] + \
               [f"auc_{c}" for c in SINIF] + ["acc", "nll", "ece", "nll_min_epoch", "train_loss_son"] + \
               [f"recall_{c}" for c in SINIF]
        for met in metr:
            ekle("varyant", met, {s: var[s][met] for s in seeds})
            ekle("referans", met, {s: ref[s][met] for s in seeds}, a.referans)
        D = {}
        for met in metr:
            D[met] = ekle("delta", f"d_{met}", {s: var[s][met] - ref[s][met] for s in seeds},
                          "geri-ayar: argmax(log p + log pi); varyant - H01" if met == "geri_ayar_bacc" else "")
        dla = ekle("delta", "d_LA_ref", {s: var[s]["val_bacc"] - la_ref[s] for s in seeds if s in la_ref},
                   "bilgi: V - (baseline + post-hoc LA tau=1)")
        db, d5, dauc, dmel = D["val_bacc"], D["son5"], D["auc_makro"], D["auc_MEL"]
        k = sum(1 for s in seeds if var[s]["val_bacc"] > ref[s]["val_bacc"])
        k_auc_neg = sum(1 for s in seeds if var[s]["auc_makro"] < ref[s]["auc_makro"])
        k_auc_pos = sum(1 for s in seeds if var[s]["auc_makro"] > ref[s]["auc_makro"])
        k_esik = math.ceil(2 * n / 3) if n else 99
        vb_ort = float(np.mean([var[s]["val_bacc"] for s in seeds])) if seeds else float("nan")
        vb_max = max([var[s]["val_bacc"] for s in seeds], default=float("nan"))
        sd_v = ort_std([var[s]["val_bacc"] for s in seeds])[1]
        sd_r = ort_std([ref[s]["val_bacc"] for s in seeds])[1]
        ep20 = sum(1 for s in seeds if var[s]["en_iyi_epoch"] >= 20)

        # on-ucus sure orani (oldurme: epoch suresi; ayni kuyruktaki referans kolu)
        vo = f"{v}-onucus"
        oran = oran_top = float("nan")
        oran_not = "on-ucus kosumu yok"
        if vo in K and a.onucus_ref in K:
            vdirs = [d for L in K[vo].values() for d in L]
            kuyruklar = {(oku_json(d / "config.json") or {}).get("kuyruk") for d in vdirs}
            rtum = [d for L in K[a.onucus_ref].values() for d in L]
            rdirs = [d for d in rtum if (oku_json(d / "config.json") or {}).get("kuyruk") in kuyruklar] or rtum
            ve = np.mean([np.mean([r["epoch_sure_sn"] for r in gecmis_oku(d)]) for d in vdirs])
            re_ = np.mean([np.mean([r["epoch_sure_sn"] for r in gecmis_oku(d)]) for d in rdirs])
            vt = np.mean([(oku_json(d / ".done") or {}).get("sure_sn", 0) for d in vdirs])
            rt = np.mean([(oku_json(d / ".done") or {}).get("sure_sn", 0) for d in rdirs])
            oran, oran_top = float(ve / re_), float(vt / rt)
            oran_not = (f"epoch: {vo} {ve:.1f}s / {a.onucus_ref} {re_:.1f}s (n={len(vdirs)}/{len(rdirs)}); "
                        f"toplam: {vt:.0f}s / {rt:.0f}s = {oran_top:.2f}")
            if kart["taslak_oran2"] and oran_top > kart["taslak_oran2"]:
                notlar.append(f"on-ucus toplam sure orani {oran_top:.2f} > kart taslagi {kart['taslak_oran2']} "
                              f"(paylasilan kapi 4.0)")
        satirlar.append({"varyant": v, "hipotez": kart["hipotez"], "grup": "kural", "metrik": "onucus_epoch_sure_orani",
                         "ort": oran, "std": float("nan"), "n": 1, "not": oran_not})
        # asama-3 sure orani vs H01 (kart beklenti taslagi; bilgi)
        es_v = ort_std([((oku_json(var_dir[s] / ".done") or {}).get("metrics") or {}).get("egitim_sure_sn") for s in seeds])[0]
        es_r = ort_std([((oku_json(ref_dir[s] / ".done") or {}).get("metrics") or {}).get("egitim_sure_sn") for s in seeds])[0]
        oran3 = es_v / es_r if es_r and not math.isnan(es_r) else float("nan")
        satirlar.append({"varyant": v, "hipotez": kart["hipotez"], "grup": "kural", "metrik": "tam_egitim_sure_orani",
                         "ort": oran3, "std": float("nan"), "n": n, "not": f"{es_v:.0f}s / H01 {es_r:.0f}s (kart taslagi <= {kart['oran3']})"})
        if kart["oran3"] and oran3 > kart["oran3"]:
            notlar.append(f"tam egitim sure orani {oran3:.2f} > kart taslagi {kart['oran3']}")
        bm = [oku_json(var_dir[s] / "bellek_meta.json") for s in seeds]
        if any(bm):
            satirlar.append({"varyant": v, "hipotez": kart["hipotez"], "grup": "kural", "metrik": "gpu_bellek_max_allocated_mb",
                             "ort": ort_std([b.get("gpu_bellek_max_allocated_mb") for b in bm if b])[0], "std": float("nan"),
                             "n": sum(1 for b in bm if b), "not": "bellek_meta.json (H05)"})

        # kural
        incele, oldur = [], []
        if db > kart["tavan"]:
            incele.append(f"db {db:+.4f} > tavan {kart['tavan']}")
        if not math.isnan(d5) and d5 > kart["tavan"]:
            incele.append(f"d5 {d5:+.4f} > tavan {kart['tavan']}")
        if dauc > 0.020:
            incele.append(f"dAUC {dauc:+.4f} > +0.020")
        if vb_ort > KIRMIZI or vb_max > KIRMIZI:
            incele.append(f"mutlak val_bacc ort {vb_ort:.4f} / max {vb_max:.4f} > {KIRMIZI}")
        cokus = []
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
        if kart["oom_kural"] and oom:
            oldur.append(f"CUDA OOM: {oom}")
        tut = (db >= 0.010 and not math.isnan(d5) and d5 >= 0.010 and k >= k_esik)
        if protokol:
            karar = "PROTOKOL HATASI"
        elif n < 3:
            karar = "YETERSIZ SEED"
        elif incele:
            karar = "INCELE"
        elif oldur:
            karar = "OLDUR"
        elif tut:
            karar = "TUT"
        else:
            karar = "UZAT (varyant + H01 seed 3,4)" if n < 5 else "OLDUR (n>=5, TUT degil)"
        temsil = (dauc > 0 and k_auc_pos >= k_esik and D["geri_ayar_bacc"] >= 0.010)
        etiket = "temsil kazanci" if temsil else "karar-siniri/secim kazanci"
        tetik = protokol + incele + oldur
        satirlar.append({"varyant": v, "hipotez": kart["hipotez"], "grup": "kural", "metrik": "karar_mekanik",
                         "ort": float("nan"), "std": float("nan"), "n": n,
                         "not": f"{karar}; k={k}/{n} (esik {k_esik}); k_AUC-={k_auc_neg} k_AUC+={k_auc_pos}; "
                                f"tetik: {tetik or '-'}; etiket: {etiket}; std V/R={sd_v:.4f}/{sd_r:.4f}"
                                + (" (>2x, raporlanir)" if sd_r and not math.isnan(sd_v) and sd_v > 2 * sd_r else "")
                                + f"; en iyi epoch=20 olan seed {ep20}/{n}"
                                + (" (>=2: '20 epoch yetersiz' notu)" if ep20 >= 2 else "")
                                + (f"; eslesmeyen seed {eslesmeyen}" if eslesmeyen else "")
                                + (f"; kart-ozel UYARI: {notlar}" if notlar else "")})
        ozet.append((v, kart["hipotez"], karar,
                     f"db={db:+.4f} d5={d5:+.4f} dAUC={dauc:+.4f} dMEL={dmel:+.4f} dBKL={D['auc_BKL']:+.4f} "
                     f"d_geri={D['geri_ayar_bacc']:+.4f} dLA={dla:+.4f} k={k}/{n} onucus_orani={oran:.2f}",
                     f"tetik={tetik or '-'}; {etiket}; notlar={notlar or '-'}; runs={ {s: d.name for s, d in var_dir.items()} }"))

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
    print(f"\n[tur2-ikincil] yazildi: {out} ({len(satirlar)} satir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
