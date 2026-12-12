#!/usr/bin/env python
"""fig_forest.dat uretici. Yalniz DWS/sonuclar CSV'lerini okur; gomulu veri yok.
Kullanim: python -I fig_forest.py <DWS yolu> <WS yolu>
Kaynak: sonuclar/k5-test-karsilastirma.csv (ad: P1,P2,RAKIP-K,RAKIP-H09@K,I-onbellek)
        sonuclar/makale-posthoc-la.csv (bolum=test, ad: PH-K, PH-H09K)
gc kodu: 1 birincil, 2 ikincil (rakip protokol), 3 post-hoc LA (kesif), 4 onbellek etkisi
"""
import csv
import sys
from pathlib import Path

dws = Path(sys.argv[1]); ws = Path(sys.argv[2])
kk = {r["ad"]: r for r in csv.DictReader(open(dws / "sonuclar/k5-test-karsilastirma.csv", encoding="utf-8"))}
ph = {r["ad"]: r for r in csv.DictReader(open(dws / "sonuclar/makale-posthoc-la.csv", encoding="utf-8"))
      if r["bolum"] == "test"}
# (y, kaynak, ad, etiket, gc)  y=7 en ustte
satirlar = [
    (7, kk, "P1", "P1", 1),
    (6, kk, "P2", "P2", 1),
    (5, kk, "RAKIP-K", "RAKIP-K", 2),
    (4, kk, "RAKIP-H09@K", "RAKIP-H09K", 2),
    (3, ph, "PH-K", "PH-K", 3),
    (2, ph, "PH-H09K", "PH-H09K", 3),
    (1, kk, "I-onbellek", "I-onbellek", 4),
]
out = ["y id delta lo hi gc"]
for y, src, ad, etiket, gc in satirlar:
    r = src[ad]
    out.append(f"{y} {etiket} {r['delta']} {r['ga95_alt']} {r['ga95_ust']} {gc}")
(ws / "figures/data").mkdir(parents=True, exist_ok=True)
(ws / "figures/data/fig_forest.dat").write_text("\n".join(out) + "\n", encoding="utf-8")
