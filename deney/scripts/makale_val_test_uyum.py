#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_val_test_uyum.py — 8 K5 kolunun val <-> test kol-siralamasi uyumu (Spearman). (makale icin sonradan eklendi — deney-gelistirici)
KESIF — sonradan, on-kayitsiz, karar uretmez.

Kol degerleri (s0-s2 ortalamasi; k5_test_analiz.py kol ozetiyle ayni tanim):
  ic_val_ort    = kaynak kosumun val_bacc'si (ic, lezyon-gruplu val, 1 504; degerlendirme_config.kaynak_val_bacc)
  resmi_val_ort = kaynak kosumun val_bacc_resmi_val'i (resmi ISIC val, 193)
  test_ort      = test_pred.csv'den yeniden hesaplanan BAcc (metrics.json test_bacc ile esit; hijyen)
Spearman: scipy.stats.spearmanr (ortalama sira, n_kol = 8). Resmi val rho, k5-test-bootstrap.json'daki 0.952 ile karsilastirilir.
Cikti: sonuclar/makale-val-test-uyum.csv (+ makale-val-test-uyum.meta.json)
Kullanim (DWS kokunden): python scripts/makale_val_test_uyum.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402


def main():
    import numpy as np
    from scipy import stats
    kay, ids, y = O.kayitlar("test")
    kol = []
    for k_ in O.KOL_SIRA:
        ks = [k for k in kay if k["kol"] == k_]
        tb = [O.bacc(y, k["t"]) for k in ks]
        hij = max(abs(b - float(k["metrik"]["test_bacc"])) for b, k in zip(tb, ks))
        kol.append({"kol": k_, "n": len(ks), "ic_val_ort": float(np.mean([float(k["val_bacc"]) for k in ks])),
                    "resmi_val_ort": float(np.mean([float(k["val_resmi"]) for k in ks])), "test_ort": float(np.mean(tb)),
                    "hijyen": hij})
    for a in ("ic_val_ort", "resmi_val_ort", "test_ort"):
        r = stats.rankdata([-o[a] for o in kol])  # 1 = en iyi
        for o, x in zip(kol, r):
            o["sira_" + a.replace("_ort", "")] = float(x)
    ozet = {}
    for a, ad in (("ic_val_ort", "ic_val(1504)<->test"), ("resmi_val_ort", "resmi_val(193)<->test")):
        s = stats.spearmanr([o[a] for o in kol], [o["test_ort"] for o in kol])
        ozet[ad] = {"rho": float(s.statistic), "p": float(s.pvalue), "n_kol": len(kol)}
    # duyarlilik: kol degerleri 4 ondalige yuvarlaninca (tablolardaki gibi) H05 ile B384-meta ic val ortalamalari esitlenir
    # (0.771683 vs 0.771723) -> ortalama sira ile rho degisir. Yalniz bilgi satiri; ana deger tam hassasiyetli olandir.
    s4 = stats.spearmanr([round(o["ic_val_ort"], 4) for o in kol], [round(o["test_ort"], 4) for o in kol])
    ozet["ic_val(1504)<->test [4 ondalik yuvarlanmis; duyarlilik]"] = {"rho": float(s4.statistic), "p": float(s4.pvalue),
                                                                       "n_kol": len(kol)}
    ref = O.oj(O.SONUC / "k5-test-bootstrap.json")["spearman_resmi_val_vs"]
    teyit = abs(ozet["resmi_val(193)<->test"]["rho"] - ref["rho"]) < 1e-12
    satir = [{"satir_turu": "kol", "kol": o["kol"], "n": o["n"], "ic_val_ort": O.f6(o["ic_val_ort"]),
              "resmi_val_ort": O.f6(o["resmi_val_ort"]), "test_ort": O.f6(o["test_ort"]), "sira_ic_val": o["sira_ic_val"],
              "sira_resmi_val": o["sira_resmi_val"], "sira_test": o["sira_test"], "karsilastirma": "", "rho": "", "p": "",
              "n_kol": "", "not": "", "etiket": O.ETIKET} for o in kol]
    for ad, v in ozet.items():
        nt = ""
        if "duyarlilik" in ad:
            nt = "tablo yuvarlamasiyla H05 = B384-meta ic val (0.7717) baglanir; ana deger tam hassasiyetli satir"
        if ad.startswith("resmi"):
            nt = f"k5-test-bootstrap.json rho {ref['rho']:.6f} -> {'TEYIT (birebir)' if teyit else 'FARKLI'}"
        satir.append({"satir_turu": "spearman", "kol": "", "n": 3, "ic_val_ort": "", "resmi_val_ort": "", "test_ort": "",
                      "sira_ic_val": "", "sira_resmi_val": "", "sira_test": "", "karsilastirma": ad, "rho": O.f6(v["rho"]),
                      "p": O.f6(v["p"]), "n_kol": v["n_kol"], "not": nt, "etiket": O.ETIKET})
    p = O.SONUC / "makale-val-test-uyum.csv"
    O.csv_yaz(p, satir)
    meta = O.damga(__file__, [p], [k["pred_yol"] for k in kay],
                   {"spearman": ozet, "k5_referans": ref, "resmi_val_teyit": teyit,
                    "hijyen_max_abs_pred_bacc_eksi_metrics": max(o["hijyen"] for o in kol)})
    (O.SONUC / "makale-val-test-uyum.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for o in kol:
        print(f"[uyum] {o['kol']:10s} ic_val {o['ic_val_ort']:.4f} ({o['sira_ic_val']:.0f})  resmi {o['resmi_val_ort']:.4f} "
              f"({o['sira_resmi_val']:.0f})  test {o['test_ort']:.4f} ({o['sira_test']:.0f})")
    for ad, v in ozet.items():
        print(f"[uyum] {ad}: rho {v['rho']:.4f} p {v['p']:.4f} n_kol {v['n_kol']}")
    print(f"[uyum] resmi val teyit (k5 {ref['rho']:.4f}): {teyit}")
    return 0 if teyit else 2


if __name__ == "__main__":
    sys.exit(main())
