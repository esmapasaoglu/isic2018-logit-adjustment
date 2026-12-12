#!/usr/bin/env python
"""fig_tau_val.dat ve fig_tau_test.dat uretici (post-hoc logit ayari tau taramasi).
Kullanim: python -I fig_tau.py <DWS yolu> <WS yolu>
Kaynak: sonuclar/makale-hakem-ek.csv (madde 6/R15: baseline256+pLA, B384+pLA; bolum val|test)
        sonuclar/makale-hakem-ek2.csv (madde R2-4: K+pLA, H01+pLA; bolum val|test)
Sutun V = '<kol>+pLA tau=<t>', deger V_ort. TEST paneli betimseldir; tau test'te SECILMEDI.
"""
import csv
import sys
from pathlib import Path

dws = Path(sys.argv[1]); ws = Path(sys.argv[2])
TAUS = ["0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2"]
SERI = [("b256", "baseline256+pLA", "makale-hakem-ek.csv"), ("B384", "B384+pLA", "makale-hakem-ek.csv"),
        ("K", "K+pLA", "makale-hakem-ek2.csv"), ("H01", "H01+pLA", "makale-hakem-ek2.csv")]
veri = {}  # (bolum, seri, tau) -> V_ort
for dosya in ("makale-hakem-ek.csv", "makale-hakem-ek2.csv"):
    for r in csv.DictReader(open(dws / "sonuclar" / dosya, encoding="utf-8")):
        if r["ad"] == "tau-tarama" and r["metrik"] == "bacc" and " tau=" in r["V"]:
            kol, tau = r["V"].rsplit(" tau=", 1)
            veri[(dosya, r["bolum"], kol, tau)] = r["V_ort"]
(ws / "figures/data").mkdir(parents=True, exist_ok=True)
for bolum in ("val", "test"):
    out = ["tau " + " ".join(s[0] for s in SERI)]
    for t in TAUS:
        out.append(t + " " + " ".join(veri[(s[2], bolum, s[1], t)] for s in SERI))
    (ws / f"figures/data/fig_tau_{bolum}.dat").write_text("\n".join(out) + "\n", encoding="utf-8")
