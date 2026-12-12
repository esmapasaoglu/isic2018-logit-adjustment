#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_test_analiz.py — K5 test SONRASI karar istatistigi (sonuclar/k5-protokol.md §2, §3, §5b; SAPMA-1). Egitim/degerlendirme YOK:
yalniz *-test kosumlarinin test_pred.csv / metrics.json / degerlendirme_config.json dosyalarini okur (CPU, ~1 dk).

Birincil (Holm, m=2): P1 = K vs B384; P2 = H09@K vs B384-meta. Ana metrik test BAcc (argmax -> 7 sinif recall ortalamasi).
  (i)  seed-eslestirilmis Delta_s = BAcc(V,s) - BAcc(R,s), s in {0,1,2}: ort +- std (ddof=1), n, eslestirilmis t (iki yanli) — rapor.
  (ii) KARAR: Delta = (1/3) sum_s [BAcc(V_s) - BAcc(R_s)] (her seed ayri; softmax ORTALANMAZ); goruntu-duzeyi eslestirilmis,
       SINIF-TABAKALI bootstrap B=10 000, RNG numpy.random.default_rng(20261203); ayni indeks kumeleri butun kosumlara ve butun
       karsilastirmalara (P1, P2, ikinciller) uygulanir. Uretim sirasi (sabit): 500'luk parcalar; her parcada siniflar 0..6 sirasiyla
       rng.integers(0, n_c, size=(500, n_c)). %95 GA = 2.5/97.5 yuzdelik; iki yanli p = min(1, 2 min[(1+#{D*<=0})/(B+1),
       (1+#{D*>=0})/(B+1)]). Holm: kucuk p'li hipotez 1.25. yuzdelik (%97.5 GA alti), reddedilirse ikincisi 2.5. yuzdelik; ilki
       reddedilmezse ikincisi reddedilmez. Esitlikte P1 once.
       GECTI (A) = Holm-duzeltilmis GA alt siniri > 0  VE  Delta >= +0.010  VE  kirmizi bayrak yok. (Esikler gevsetilmez.)
Kirmizi bayraklar: R1 (SAPMA-1, k5t R1 CSV'si; varsa) · R2 ckpt sha256 != sonuclar/k5-test-ckpt-listesi.csv (+ -ek.csv) ·
  R3 test.csv sha256 != manifest / n != 1512 · R4 herhangi bir tek modelin test BAcc'si > 0.885 · R5 Delta_test > Delta_val + 0.040
  (o P icin INCELE) · R6 test_ anahtari '-test' disi varyantta. Ek hijyen: test_pred'den yeniden hesaplanan BAcc = metrics test_bacc;
  butun tahmin dosyalarinda ayni image_id sirasi; ayni kaynak icin birden cok test kosumu -> ILK kosum birincil, 'ikinci acilis' bayragi.
Ikincil (duzeltmesiz, 'kesif'): rakip protokol satirlari K - baseline256, H09@K - baseline256 (+ §5b listesi; H01/H05/K n=5).
  Kol ozeti: test BAcc ort+-std, makro AUC, MEL/DF recall, val ort; metadata'li kollarda maskeli BAcc'ler, yas-eksik ve kaynak
  (external) alt gruplari; resmi val (val_bacc_resmi_val) ile test kol siralamasinin Spearman uyumu.

Modlar:
  --mod test   : runs/*_<varyant>-test_s<N>/ (K5 tek acilis sonrasi)
  --mod prova  : KURU PROVA — her kaynak kosumun val_pred.csv'si 'test tahmini' yerine kullanilir (VAL; test acilmaz). Ciktilar
                 'PROVA-val' on ekli; karar sayilmaz. Eksik kollar/seed'ler n<3 ile isaretlenir.
Ciktilar (on ek --cikti, varsayilan sonuclar/k5-test): -kosum.csv, -kol-ozet.csv, -karsilastirma.csv, -analiz.md, -bootstrap.json
Kullanim (WS kokunden):  python scripts/k5_test_analiz.py --mod test
                         python scripts/k5_test_analiz.py --mod prova --cikti sonuclar/k5-analiz-PROVA-val
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
TEST_SHA = "296ef2363bbbf398d130494c49637bb2c3ef10aef62097323105657e9072e855"
TEST_N = 1512
B_VARS, TOHUM, PARCA = 10_000, 20261203, 500
ESIK_DELTA, R4_TAVAN, R5_PAY = 0.010, 0.885, 0.040
S3, S5 = ["0", "1", "2"], ["0", "1", "2", "3", "4"]
# (ad, V, R, seed'ler, tur, etiket)
KARS = [
    ("P1", "K", "B384", S3, "birincil", "goruntu-tek, ayni onbellek (adil rakip)"),
    ("P2", "H09@K", "B384-meta", S3, "birincil", "cok-modlu adil kiyas"),
    ("RAKIP-K", "K", "baseline256", S3, "rakip", "rakip yayimlanmis protokol; onbellek farki dahil"),
    ("RAKIP-H09@K", "H09@K", "baseline256", S3, "rakip", "rakip yayimlanmis protokol; cok-modlu, rakip goruntu-tek; onbellek farki dahil"),
    ("I-meta384", "H09-384", "H05", S3, "kesif", "384'te metadata etkisi"),
    ("I-cozunurluk-meta", "H09-384", "H09@K", S3, "kesif", "metadata modelinde cozunurluk (tek fark --img)"),
    ("I-meta224", "H09@K", "K", S3, "kesif", "224'te metadata etkisi"),
    ("I-meta-rakip", "B384-meta", "B384", S3, "kesif", "rakipte metadata etkisi"),
    ("I-onbellek", "B384", "baseline256", S3, "kesif", "onbellek 256->384 (R1 adalet)"),
    ("I-kaynak", "K", "H01", S3, "kesif", "kaynak ayrintisi (onbellek) LA ebeveyninde"),
    ("I-LA", "H01", "baseline256", S3, "kesif", "LA-kayip"),
    ("I-kaynak-n5", "K", "H01", S5, "kesif", "n=5 (s3,s4 baska oturum)"),
    ("I-cozunurluk-n5", "H05", "K", S5, "kesif", "n=5 (s3,s4 baska oturum)"),
    ("I-zincir-n5", "H05", "H01", S5, "kesif", "n=5 (s3,s4 baska oturum)"),
]


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


T = modul_yukle("k5_test_degerlendir_mod", WS / "scripts" / "k5_test_degerlendir.py")
VARYANT_KOL = {v: k for k, (v, _, _) in T.KOLLAR.items()}


def oj(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return {}


def pred_oku(yol: Path):
    import numpy as np
    with open(yol, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return ([r["image_id"] for r in rows], np.array([int(r["gercek_idx"]) for r in rows]),
            np.array([int(r["tahmin_idx"]) for r in rows]))


def bacc(y, t):
    import numpy as np
    return float(np.mean([np.mean(t[y == c] == c) for c in np.unique(y)]))


# ───────────────────────── kosumlari topla ─────────────────────────
def test_kosumlari(runs: Path):
    """kaynak_run_id -> [test kosum dizinleri] (ada gore sirali; ilki birincil)."""
    out = {}
    for d in sorted(runs.glob("*-test_s*/")):
        c, dn, dc = oj(d / "config.json"), oj(d / ".done"), oj(d / "degerlendirme_config.json")
        if not str(c.get("varyant", "")).endswith("-test") or dn.get("rc") != 0 or not dc.get("kaynak_run_id"):
            continue
        out.setdefault(dc["kaynak_run_id"], []).append(d)
    return out


def topla(a):
    """-> liste: {kol, seed, kaynak, pred, metrik, val_bacc, val_resmi, dc, ek_acilis}"""
    kayit = []
    if a.mod == "test":
        for kaynak, dizinler in test_kosumlari(Path(a.runs)).items():
            d = dizinler[0]
            dc, m = oj(d / "degerlendirme_config.json"), oj(d / "metrics.json")
            kol = VARYANT_KOL.get(dc.get("kaynak_varyant"))
            if kol is None:
                continue
            km = oj(Path(a.runs) / kaynak / "metrics.json")
            kayit.append({"kol": kol, "seed": str(dc.get("kaynak_seed")), "kaynak": kaynak, "kosum": d.name,
                          "pred": d / "test_pred.csv", "metrik": m, "bacc_metrik": m.get("test_bacc"),
                          "val_bacc": dc.get("kaynak_val_bacc", km.get("val_bacc")),
                          "val_resmi": km.get("val_bacc_resmi_val"), "dc": dc, "ek_acilis": [x.name for x in dizinler[1:]]})
    else:  # PROVA: val_pred.csv
        for kol, (v, bir, ik) in T.KOLLAR.items():
            for s in bir + ik:
                ad = T.kosum_bul(v, s)
                if not ad:
                    continue
                d = ad[-1]
                m = oj(d / "metrics.json")
                kayit.append({"kol": kol, "seed": s, "kaynak": d.name, "kosum": d.name + " (PROVA: val_pred)",
                              "pred": d / "val_pred.csv", "metrik": m, "bacc_metrik": m.get("val_bacc"),
                              "val_bacc": m.get("val_bacc"), "val_resmi": m.get("val_bacc_resmi_val"),
                              "dc": {"kaynak_run_id": d.name, "ckpt_sha256": T.sha256(d / "ckpt" / "best.pt")
                                     if (d / "ckpt" / "best.pt").exists() else None}, "ek_acilis": []})
    return kayit


# ───────────────────────── bayraklar ─────────────────────────
def liste_sha(yol_list):
    out = {}
    for p in yol_list:
        if p.exists():
            for r in csv.DictReader(open(p, encoding="utf-8")):
                if r.get("dosya", "ckpt/best.pt") == "ckpt/best.pt":
                    out[r["kaynak_run_id"]] = r.get("sha256") or r.get("ckpt_sha256")
    return out


def bayraklar(a, kayit):
    B = {"R1": None, "R2": [], "R3": [], "R4": [], "R6": [], "hijyen": [], "ikinci_acilis": []}
    r1 = Path(a.r1_csv) if a.r1_csv else None
    if r1 and not r1.is_absolute():
        r1 = WS / r1
    if r1 and r1.exists():
        ok, rapor = T.r1_denetle(r1)
        B["R1"] = {"ok": ok, "rapor": rapor}
    elif a.mod == "test":  # test modunda R1 kaniti zorunlu (k5-protokol §4.3 / SAPMA-1); yoksa kuresel bayrak
        B["R1"] = {"ok": False, "rapor": [f"R1 CSV yok: {r1}"]}
    else:
        B["R1"] = "PROVA: degerlendirilmedi"
    lst = liste_sha([WS / "sonuclar" / "k5-test-ckpt-listesi.csv", WS / "sonuclar" / "k5-test-ckpt-listesi-ek.csv"])
    for k in kayit:
        sha = k["dc"].get("ckpt_sha256")
        if lst.get(k["kaynak"]) is None:
            B["R2"].append(f"{k['kaynak']}: listede yok")
        elif sha != lst[k["kaynak"]]:
            B["R2"].append(f"{k['kaynak']}: sha {str(sha)[:12]} != liste {lst[k['kaynak']][:12]}")
        if a.mod == "test":
            if k["dc"].get("test_csv_sha256") != TEST_SHA or k["metrik"].get("test_n") != TEST_N:
                B["R3"].append(f"{k['kosum']}: sha {str(k['dc'].get('test_csv_sha256'))[:12]} n {k['metrik'].get('test_n')}")
        if k["bacc_yeni"] > R4_TAVAN:
            B["R4"].append(f"{k['kol']}/s{k['seed']}: {k['bacc_yeni']:.4f} > {R4_TAVAN}")
        if k["bacc_metrik"] is None or abs(k["bacc_yeni"] - float(k["bacc_metrik"])) > 1e-9:
            B["hijyen"].append(f"{k['kosum']}: pred BAcc {k['bacc_yeni']:.6f} != metrics {k['bacc_metrik']}")
        if k["ek_acilis"]:
            B["ikinci_acilis"].append(f"{k['kaynak']}: ek {k['ek_acilis']}")
    for mf in Path(a.runs).glob("*/metrics.json"):
        m = oj(mf)
        if any(x.lower().startswith("test") for x in m) and not str(oj(mf.parent / "config.json").get("varyant", "")).endswith("-test"):
            B["R6"].append(mf.parent.name)
    return B


# ───────────────────────── bootstrap ─────────────────────────
def bootstrap(y, dogru, B, tohum, parca=PARCA):
    """dogru: (K, N) bool. -> (K, B) float32 BAcc. Sinif-tabakali; uretim sirasi docstring'de."""
    import numpy as np
    rng = np.random.default_rng(tohum)
    siniflar = sorted(set(int(c) for c in y))
    idx_c = {c: np.flatnonzero(y == c) for c in siniflar}
    out = np.empty((dogru.shape[0], B), dtype=np.float32)
    for bas in range(0, B, parca):
        n = min(parca, B - bas)
        rec = np.zeros((dogru.shape[0], n), dtype=np.float64)
        for c in siniflar:
            ii = idx_c[c][rng.integers(0, len(idx_c[c]), size=(n, len(idx_c[c])))]
            rec += dogru[:, ii].mean(axis=2)
        out[:, bas:bas + n] = rec / len(siniflar)
    return out


def p_iki(d):
    import numpy as np
    B = len(d)
    return float(min(1.0, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))))


def main(argv=None):
    import numpy as np
    from scipy import stats
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mod", choices=["test", "prova"], required=True)
    p.add_argument("--runs", default=str(WS / "runs"))
    p.add_argument("--cikti", default=None)
    p.add_argument("--r1-csv", default="sonuclar/k5-val-yeniden-uretim-k5t-gpu.csv")
    p.add_argument("--B", type=int, default=B_VARS)
    a = p.parse_args(argv)
    if a.mod == "prova":
        T.test_erisim_kilidi()  # kuru provada test dosyasi acilamaz
    on = Path(a.cikti or ("sonuclar/k5-test" if a.mod == "test" else "sonuclar/k5-analiz-PROVA-val"))
    on = on if on.is_absolute() else WS / on
    etiket = "TEST" if a.mod == "test" else "PROVA-val (KARAR DEGIL)"

    kayit = topla(a)
    if not kayit:
        raise SystemExit("HATA: degerlendirilecek kosum yok")
    ref_ids = None
    for k in kayit:
        ids, y, t = pred_oku(k["pred"])
        if ref_ids is None:
            ref_ids, y_ref = ids, y
        if ids != ref_ids or not np.array_equal(y, y_ref):
            raise SystemExit(f"HATA: {k['kosum']}: image_id sirasi / gercek etiketler digerleriyle ayni degil (eslestirme bozulur)")
        k["t"], k["bacc_yeni"] = t, bacc(y, t)
    y = y_ref
    BY = bayraklar(a, kayit)
    anahtar = {(k["kol"], k["seed"]): i for i, k in enumerate(kayit)}
    dogru = np.stack([k["t"] == y for k in kayit])
    boot = bootstrap(y, dogru, a.B, TOHUM)
    tam = np.array([k["bacc_yeni"] for k in kayit])
    kuresel = bool((isinstance(BY["R1"], dict) and not BY["R1"]["ok"]) or BY["R2"] or BY["R3"] or BY["R6"] or BY["hijyen"])

    sonuc = []
    for ad, V, Rr, seeds, tur, et in KARS:
        ss = [s for s in seeds if (V, s) in anahtar and (Rr, s) in anahtar]
        satir = {"ad": ad, "tur": tur, "V": V, "R": Rr, "etiket": et, "n": len(ss), "seedler": ",".join(ss)}
        if len(ss) < 2 or (tur == "birincil" and a.mod == "test" and len(ss) < 3):
            satir["durum"] = f"DEGERLENDIRILEMEDI (n={len(ss)})"
            sonuc.append(satir)
            continue
        iv, ir = [anahtar[(V, s)] for s in ss], [anahtar[(Rr, s)] for s in ss]
        ds = tam[iv] - tam[ir]
        dstar = (boot[iv] - boot[ir]).mean(axis=0)
        dval = [float(kayit[i]["val_bacc"]) - float(kayit[j]["val_bacc"]) for i, j in zip(iv, ir)
                if kayit[i]["val_bacc"] is not None and kayit[j]["val_bacc"] is not None]
        satir.update({"delta": float(ds.mean()), "delta_seed": ";".join(f"{x:+.4f}" for x in ds),
                      "std": float(ds.std(ddof=1)), "t_p": float(stats.ttest_rel(tam[iv], tam[ir]).pvalue),
                      "ga95_alt": float(np.percentile(dstar, 2.5)), "ga95_ust": float(np.percentile(dstar, 97.5)),
                      "yuzdelik_1_25": float(np.percentile(dstar, 1.25)), "p_boot": p_iki(dstar),
                      "delta_val": float(np.mean(dval)) if dval else None,
                      "R4": any(kayit[i]["bacc_yeni"] > R4_TAVAN for i in iv + ir)})
        satir["R5"] = bool(satir["delta_val"] is not None and satir["delta"] > satir["delta_val"] + R5_PAY)
        satir["durum"] = "hesaplandi"
        sonuc.append(satir)

    # Holm (m=2) — eksik P icin p=1 (m korunur, tutucu)
    bir = [s for s in sonuc if s["tur"] == "birincil"]
    sira = sorted(bir, key=lambda s: (s.get("p_boot", 1.0), s["ad"]))
    onceki_red = True
    for k, s in enumerate(sira):
        if s["durum"] != "hesaplandi":
            s.update({"holm_sira": k + 1, "holm_alt": None, "holm_red": False, "karar": s["durum"]})
            onceki_red = False
            continue
        alt = s["yuzdelik_1_25"] if k == 0 else s["ga95_alt"]
        red = bool(onceki_red and alt > 0)
        onceki_red = red
        bay = [n for n, v in (("R1/R2/R3/R6/hijyen", kuresel), ("R4", s["R4"]), ("R5-INCELE", s["R5"])) if v]
        gecti = red and s["delta"] >= ESIK_DELTA and not bay
        s.update({"holm_sira": k + 1, "holm_alt": alt, "holm_red": red, "bayrak": ",".join(bay),
                  "karar": ("GECTI (A-olcutu)" if gecti else "GECMEDI") + ("" if a.mod == "test" else " [PROVA]")})

    # ── ciktilar ──
    on.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{on}-kosum.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kol", "seed", "kaynak", "kosum", "bacc", "bacc_metrics", "val_bacc", "val_bacc_resmi_val", "ckpt_sha256"])
        for k in kayit:
            w.writerow([k["kol"], k["seed"], k["kaynak"], k["kosum"], f"{k['bacc_yeni']:.6f}", k["bacc_metrik"], k["val_bacc"],
                        k["val_resmi"], k["dc"].get("ckpt_sha256")])
    pre = "test_" if a.mod == "test" else "val_"
    kol_ozet = []
    for kol in T.KOLLAR:
        ks = [k for k in kayit if k["kol"] == kol]
        b3 = [k["bacc_yeni"] for k in ks if k["seed"] in S3]
        if not ks:
            continue
        o = {"kol": kol, "n_birincil": len(b3), "bacc_ort": float(np.mean(b3)) if b3 else None,
             "bacc_std": float(np.std(b3, ddof=1)) if len(b3) > 1 else None,
             "n_tum": len(ks), "bacc_ort_tum": float(np.mean([k["bacc_yeni"] for k in ks])),
             "val_ort": float(np.mean([float(k["val_bacc"]) for k in ks if k["seed"] in S3 and k["val_bacc"] is not None] or [np.nan])),
             "resmi_val_ort": float(np.mean([float(k["val_resmi"]) for k in ks if k["seed"] in S3 and k["val_resmi"] is not None] or [np.nan]))}
        for anah in (f"{pre}auc_makro", f"{pre}recall_MEL", f"{pre}recall_DF", "test_bacc_meta_maskeli", "test_bacc_yas_maskeli",
                     "test_bacc_cinsiyet_maskeli", "test_bacc_konum_maskeli"):
            v = [k["metrik"].get(anah) for k in ks if k["seed"] in S3 and k["metrik"].get(anah) is not None]
            if v:
                o[anah] = float(np.mean(v))
        for anah in ("yas_eksik_bacc", "yas_var_bacc", "kaynak_external_bacc"):
            v = [k["metrik"].get("alt_grup", {}).get(anah) for k in ks if k["seed"] in S3]
            v = [x for x in v if x is not None]
            if v:
                o["alt_" + anah] = float(np.mean(v))
        kol_ozet.append(o)
    alanlar = []
    for o in kol_ozet:
        alanlar += [x for x in o if x not in alanlar]
    with open(f"{on}-kol-ozet.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(kol_ozet)
    alanlar = []
    for s in sonuc:
        alanlar += [x for x in s if x not in alanlar]
    with open(f"{on}-karsilastirma.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(sonuc)
    rv = [(o["resmi_val_ort"], o["bacc_ort"]) for o in kol_ozet if o["bacc_ort"] is not None and not math.isnan(o["resmi_val_ort"])]
    rho = stats.spearmanr([x for x, _ in rv], [z for _, z in rv]) if len(rv) >= 3 else None
    meta = {"zaman": datetime.now().isoformat(timespec="seconds"), "mod": a.mod, "B": a.B, "tohum": TOHUM, "parca": PARCA,
            "tabaka": "gercek sinif (sinif sayilari sabit)", "n_goruntu": int(len(y)), "kosum_sayisi": len(kayit),
            "numpy": np.__version__, "betik_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "bayraklar": BY, "spearman_resmi_val_vs": (None if rho is None else
                                                      {"rho": float(rho.statistic), "p": float(rho.pvalue), "n_kol": len(rv)})}
    Path(f"{on}-bootstrap.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    L = [f"# K5 karar istatistigi — {etiket}", "",
         f"*{meta['zaman']} · `scripts/k5_test_analiz.py --mod {a.mod}` · {len(kayit)} kosum, {len(y)} goruntu · bootstrap B={a.B}, "
         f"tohum {TOHUM}, sinif-tabakali · protokol `sonuclar/k5-protokol.md` (+ SAPMA-1)*", "",
         "## Birincil (Holm, m=2)", "",
         "| P | V vs R | n | Delta (puan) | seed Delta | t p | %95 GA | Holm alt | p_boot | Delta_val | bayrak | karar |",
         "|---|---|---|---:|---|---:|---|---:|---:|---:|---|---|"]
    for s in sonuc:
        if s["tur"] != "birincil":
            continue
        if s["durum"] != "hesaplandi":
            L.append(f"| {s['ad']} | {s['V']} vs {s['R']} | {s['n']} | — | — | — | — | — | — | — | — | {s['durum']} |")
            continue
        dv = "-" if s["delta_val"] is None else f"{100 * s['delta_val']:+.2f}"
        L.append(f"| {s['ad']} | {s['V']} vs {s['R']} | {s['n']} | {100 * s['delta']:+.2f} | {s['delta_seed']} | {s['t_p']:.3f} | "
                 f"[{100 * s['ga95_alt']:+.2f}, {100 * s['ga95_ust']:+.2f}] | {100 * s['holm_alt']:+.2f} | {s['p_boot']:.4f} | "
                 f"{dv} | {s.get('bayrak') or '-'} | **{s['karar']}** |")
    L += ["", "## Ikincil (duzeltmesiz; rakip protokol + kesif)", "",
          "| ad | V vs R | n | Delta (puan) | %95 GA | p_boot | etiket |", "|---|---|---|---:|---|---:|---|"]
    for s in sonuc:
        if s["tur"] == "birincil":
            continue
        if s["durum"] != "hesaplandi":
            L.append(f"| {s['ad']} | {s['V']} vs {s['R']} | {s['n']} | — | — | — | {s['durum']} |")
        else:
            L.append(f"| {s['ad']} | {s['V']} vs {s['R']} | {s['n']} | {100 * s['delta']:+.2f} | "
                     f"[{100 * s['ga95_alt']:+.2f}, {100 * s['ga95_ust']:+.2f}] | {s['p_boot']:.4f} | {s['etiket']} |")
    L += ["", "## Kol ozeti (s0-s2)", "", "| kol | n | BAcc ort +- std | val ort | resmi val ort |", "|---|---|---|---|---|"]
    for o in kol_ozet:
        L.append(f"| {o['kol']} | {o['n_birincil']} | {o['bacc_ort']:.4f} +- {(o['bacc_std'] or 0):.4f} | {o['val_ort']:.4f} | "
                 f"{o['resmi_val_ort']:.4f} |")
    L += ["", "## Bayraklar", ""] + [f"- **{k}**: {v if v not in ([], None) else 'yok'}" for k, v in BY.items()]
    if meta["spearman_resmi_val_vs"]:
        L.append(f"- resmi val ↔ {('test' if a.mod == 'test' else 'val')} kol sirasi Spearman rho = "
                 f"{meta['spearman_resmi_val_vs']['rho']:.3f} (n_kol {meta['spearman_resmi_val_vs']['n_kol']})")
    Path(f"{on}-analiz.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    for s in sonuc:
        if s["tur"] == "birincil":
            print(f"[k5-analiz] {etiket} {s['ad']}: {s.get('karar', s['durum'])} "
                  + ("" if s["durum"] != "hesaplandi" else
                     f"Delta {100 * s['delta']:+.2f} GA [{100 * s['ga95_alt']:+.2f}, {100 * s['ga95_ust']:+.2f}] "
                     f"Holm alt {100 * s['holm_alt']:+.2f} p {s['p_boot']:.4f} bayrak {s.get('bayrak') or '-'}"))
    print(f"[k5-analiz] -> {on}-{{kosum,kol-ozet,karsilastirma}}.csv, -analiz.md, -bootstrap.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
