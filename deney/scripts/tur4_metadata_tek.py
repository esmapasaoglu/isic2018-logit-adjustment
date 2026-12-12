#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur4_metadata_tek.py — H09 "metadata-tek teshis" (hipotezler/H09.md yan-etki (3); CPU, egitim yalniz sklearn).
LogisticRegression(multinomial, class_weight='balanced') — H09 sarmalayicisinin AYNI 18 ozniteligi (MetaKodlayici:
yas_z, yas_eksik, sex_male, sex_female, loc_<train konumlari>; sozluk ve yas ort./std yalniz train.csv) —
train.csv -> val.csv; val BAcc + makro AUC. Yalniz rapor + INCELE esigi (val BAcc > 0.60 -> sutun sizintisi kuskusu).
Kalibrasyonsuz saglik araligi (kart): 0.30 ... 0.50.

Okur: data/splits/train.csv, data/splits/val.csv (yalniz age/sex/localization + label_idx; kaynak/edinim sutunlari OKUNMAZ).
test.csv OKUNMAZ. Cikti: sonuclar/tur4-metadata-tek.csv (+ stdout).

Kullanim (WS kokunden):  python scripts/tur4_metadata_tek.py [--cikti sonuclar/tur4-metadata-tek.csv]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import rakip_kos as R  # noqa: E402

INCELE_ESIK = 0.60
SAGLIK = (0.30, 0.50)


def h09_modul():
    ad = "h09_metadata_fuzyon_kos"
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, WS / "varyantlar/h09-metadata-fuzyon/kos.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cikti", default="sonuclar/tur4-metadata-tek.csv")
    a = ap.parse_args()
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    H09 = h09_modul()
    splits = WS / "data/splits"
    beklenen = json.loads((splits / "isic2018_seed42.json").read_text(encoding="utf-8")).get("dosyalar", {})
    tr = R.split_oku(splits, "train", beklenen)
    va = R.split_oku(splits, "val", beklenen)
    kd = H09.MetaKodlayici(tr)
    Xtr = np.stack([kd.kodla(r) for r in tr])
    Xva = np.stack([kd.kodla(r) for r in va])
    ytr = np.array([int(r["label_idx"]) for r in tr])
    yva = np.array([int(r["label_idx"]) for r in va])
    try:
        lr = LogisticRegression(multi_class="multinomial", class_weight="balanced", max_iter=5000, random_state=0)
    except TypeError:  # sklearn >= 1.7: multinomial varsayilan, parametre kaldirildi
        lr = LogisticRegression(class_weight="balanced", max_iter=5000, random_state=0)
    lr.fit(Xtr, ytr)
    p = lr.predict_proba(Xva)
    t = p.argmax(1)
    bacc = float(balanced_accuracy_score(yva, t))
    aucs = {c: float(roc_auc_score((yva == k).astype(int), p[:, k])) for k, c in enumerate(R.SINIFLAR)}
    auc_m = float(np.mean(list(aucs.values())))
    rec = {c: float((t[yva == k] == k).mean()) for k, c in enumerate(R.SINIFLAR)}
    durum = ("INCELE (> 0.60: sutun sizintisi kuskusu)" if bacc > INCELE_ESIK else
             ("saglik araligi icinde" if SAGLIK[0] <= bacc <= SAGLIK[1] else "saglik araligi DISINDA (kalibrasyonsuz tahmin; INCELE degil)"))
    satirlar = [("val_bacc", bacc), ("val_auc_makro", auc_m)] + [(f"val_auc_{c}", v) for c, v in aucs.items()] + \
               [(f"val_recall_{c}", v) for c, v in rec.items()]
    out = Path(a.cikti)
    out = out if out.is_absolute() else WS / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metrik", "deger", "not"])
        for k, v in satirlar:
            w.writerow([k, f"{v:.6f}", ""])
        w.writerow(["karar_mekanik", "", durum])
        w.writerow(["oznitelikler", kd.boyut, " ".join(kd.oznitelikler)])
        w.writerow(["model", "", "LogisticRegression(multinomial, class_weight=balanced, max_iter=5000), train.csv -> val.csv"])
        w.writerow(["zaman", "", datetime.now().isoformat(timespec="seconds")])
    print(f"[metadata-tek] {kd.boyut} oznitelik; train {len(tr)} -> val {len(va)}: val BAcc {bacc:.4f}, makro AUC {auc_m:.4f} "
          f"-> {durum}")
    print(f"[metadata-tek] recall: { {c: round(v, 3) for c, v in rec.items()} }")
    print(f"[metadata-tek] AUC: { {c: round(v, 3) for c, v in aucs.items()} }")
    print(f"[metadata-tek] yazildi: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
