#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_ortak.py — makale icin SONRADAN eklenen analiz betiklerinin (scripts/makale_*.py) ortak yardimcilari.
(makale icin sonradan eklendi — deney-gelistirici, 2026-12-04)

EGITIM / YENIDEN CIKARIM / YENI TEST DEGERLENDIRMESI YOK. Yalniz mevcut kayitli tahmin dosyalari okunur:
  test: runs/<id>_<varyant>-test_s<seed>/test_pred.csv + metrics.json (K5 tek acilisinin kayitlari)
  val : runs/<kaynak_run_id>/val_pred.csv + metrics.json (test'e giren AYNI kaynak koşumlar)
Kol <-> kosum eslemesi scripts/k5_test_analiz.py'nin topla() fonksiyonuyla yapilir (karar analiziyle ayni eşleme).
Test etiketi test_pred.csv'nin gercek_idx sutunundan okunur; data/splits/test.csv ACILMAZ (audit kancasi ile zorlanir).
Mevcut betikler/varyantlar/rakip kodu DEGISTIRILMEZ (yalniz modul olarak yuklenir).
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
SONUC = WS / "sonuclar"
ETIKET = "KESIF — sonradan, on-kayitsiz, karar uretmez"
SINIF = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
NV = SINIF.index("NV")
S3 = ["0", "1", "2"]


def _test_csv_kilidi():
    """data/splits/test.csv ve resmi Task3_Test_ dosyalari bu betiklerde ACILAMAZ (etiket test_pred.csv'den)."""
    def kanca(olay, arg):
        if olay == "open" and arg:
            yol = arg[0]
            if isinstance(yol, (str, bytes, os.PathLike)):
                s = os.fsdecode(yol).replace("\\", "/")
                if s.endswith("splits/test.csv") or "Task3_Test_" in s:
                    raise PermissionError(f"makale_*: test.csv acilamaz (yalniz test_pred.csv): {s}")
    sys.addaudithook(kanca)


_test_csv_kilidi()


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


# k5_test_analiz: topla(), bootstrap(), p_iki(), TOHUM, B_VARS — birebir ayni fonksiyonlar (kopya degil, import)
A = modul_yukle("k5_test_analiz_mod", WS / "scripts" / "k5_test_analiz.py")
T = A.T  # k5_test_degerlendir (KOLLAR)
KOL_SIRA = list(T.KOLLAR)


def oj(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pred_tam(yol: Path):
    """-> ids, y (gercek_idx), t (tahmin_idx), P (N,7) float64 olasilik (6 ondalik)."""
    import numpy as np
    with open(yol, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in rows]
    y = np.array([int(r["gercek_idx"]) for r in rows])
    t = np.array([int(r["tahmin_idx"]) for r in rows])
    P = np.array([[float(r[f"p_{s}"]) for s in SINIF] for r in rows], dtype=np.float64)
    return ids, y, t, P


def kayitlar(bolum: str, seeds=S3):
    """bolum in {'test','val'} -> (liste, ids, y). Her kayit: kol, seed, kaynak, kosum, pred_yol, metrik, P, t, val_bacc, val_resmi.
    val: test'e giren AYNI kaynak kosumun val_pred.csv'si ve kendi metrics.json'u."""
    import numpy as np
    kay = A.topla(SimpleNamespace(mod="test", runs=str(RUNS)))
    kay = [k for k in kay if k["seed"] in seeds]
    ref_ids = y_ref = None
    out = []
    for k in sorted(kay, key=lambda k: (KOL_SIRA.index(k["kol"]), k["seed"])):
        if bolum == "test":
            yol, m = Path(k["pred"]), k["metrik"]
        else:
            yol, m = RUNS / k["kaynak"] / "val_pred.csv", oj(RUNS / k["kaynak"] / "metrics.json")
        ids, y, t, P = pred_tam(yol)
        if ref_ids is None:
            ref_ids, y_ref = ids, y
        if ids != ref_ids or not np.array_equal(y, y_ref):
            raise SystemExit(f"HATA: {yol}: image_id sirasi / gercek etiket digerleriyle ayni degil")
        out.append({"kol": k["kol"], "seed": k["seed"], "kaynak": k["kaynak"], "kosum": k["kosum"],
                    "pred_yol": str(yol.relative_to(WS)).replace("\\", "/"), "metrik": m, "P": P, "t": t,
                    "val_bacc": k["val_bacc"], "val_resmi": k["val_resmi"]})
    # her kol s0-s2 tam mi
    for kol in KOL_SIRA:
        n = sum(1 for k in out if k["kol"] == kol)
        if n != len(seeds):
            raise SystemExit(f"HATA: {bolum} {kol}: {n} kosum (beklenen {len(seeds)})")
    return out, ref_ids, y_ref


def bacc(y, t):
    return A.bacc(y, t)


def damga(betik: str, ciktilar, girdiler, ek=None):
    """Kod koken damgasi: betik sha256 + zaman + surumler + girdi dosya listesi."""
    import numpy as np
    d = {"zaman": datetime.now().isoformat(timespec="seconds"), "etiket": ETIKET,
         "betik": f"scripts/{Path(betik).name}", "betik_sha256": sha256(betik),
         "makale_ortak_sha256": sha256(__file__),
         "k5_test_analiz_sha256": sha256(WS / "scripts" / "k5_test_analiz.py"),
         "numpy": np.__version__, "python": sys.version.split()[0],
         "ciktilar": [str(Path(c).relative_to(WS)).replace("\\", "/") for c in ciktilar], "girdiler": girdiler}
    if ek:
        d.update(ek)
    return d


def csv_yaz(yol, satirlar, alanlar=None):
    if alanlar is None:
        alanlar = []
        for s in satirlar:
            alanlar += [x for x in s if x not in alanlar]
    with open(yol, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(satirlar)


def f6(x):
    import math
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return f"{x:.6f}"
