#!/usr/bin/env python
"""fig_ladder.dat uretici (kol basina test BAcc ort +- std, n=3 tohum).
Kullanim: python -I fig_ladder.py <DWS yolu> <WS yolu>
Kaynak: sonuclar/k5-test-kol-ozet.csv (bacc_ort, bacc_std); sonuclar/makale-posthoc-la.csv (bolum=test: bacc_R_ort, bacc_R_std)
gc: 1 CE, 2 CE + post-hoc LA (tau=1), 3 egitimli LA
"""
import csv
import sys
from pathlib import Path

dws = Path(sys.argv[1]); ws = Path(sys.argv[2])
ko = {r["kol"]: r for r in csv.DictReader(open(dws / "sonuclar/k5-test-kol-ozet.csv", encoding="utf-8"))}
ph = {r["ad"]: r for r in csv.DictReader(open(dws / "sonuclar/makale-posthoc-la.csv", encoding="utf-8"))
      if r["bolum"] == "test"}
# (y, etiket, kaynak tipi, anahtar, gc); PH-LA satiri R=baseline256+postLA, PH-K R=B384+postLA, PH-H09K R=B384-meta+postLA
satirlar = [
    (9, "B384", "ko", "B384", 1), (8, "B384+pLA", "ph", "PH-K", 2), (7, "K", "ko", "K", 3),
    (6, "baseline256", "ko", "baseline256", 1), (5, "baseline256+pLA", "ph", "PH-LA", 2), (4, "H01", "ko", "H01", 3),
    (3, "B384-meta", "ko", "B384-meta", 1), (2, "B384-meta+pLA", "ph", "PH-H09K", 2), (1, "H09@K", "ko", "H09@K", 3),
]
out = ["y arm mean std gc"]
for y, et, tip, anahtar, gc in satirlar:
    if tip == "ko":
        r = ko[anahtar]; m, s = r["bacc_ort"], r["bacc_std"]
    else:
        r = ph[anahtar]; m, s = r["bacc_R_ort"], r["bacc_R_std"]
    out.append(f"{y} {et} {m} {s} {gc}")
(ws / "figures/data").mkdir(parents=True, exist_ok=True)
(ws / "figures/data/fig_ladder.dat").write_text("\n".join(out) + "\n", encoding="utf-8")
