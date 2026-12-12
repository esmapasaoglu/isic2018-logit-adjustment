#!/usr/bin/env python
"""ISIC 2018 Task 3 -- deney split'lerini bir kez uretir ve dosyaya sabitler (K2, V3/V4).

    python split_olustur.py --veri WS/data [--seed 42 --val-oran 0.15]

Karar (data_manifest.md'de gerekceli):
  * test.csv      = resmi ISIC 2018 Task 3 test (1512, resmi GT).  KILITLI -- K5'e kadar okunmaz.
  * val.csv       = resmi training'den lesion_id GRUPLU (+ GRUP_BIRLESTIR: dogrulanmis kopya) + sinif-TABAKALI ayrilan ~%15
                    (StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed),
                    katlar 0,1,2 birlesimi = 3/20 = %15). Model secimi/HP aramasi/erken durdurma.
  * train.csv     = resmi training'in geri kalani (~%85).
  * resmi_val.csv = resmi validation (193) -- ikincil rapor kumesi; secim icin KULLANILMAZ.

Koşumlar split'i yeniden uretmez; bu betigin yazdigi CSV'leri okur ve
splits/isic2018_seed<k>.json icindeki sha256 ile dogrular.
Betik deterministiktir: ayni girdi + seed -> bayt-bayt ayni CSV (tekrar kosulursa hash'ler karsilastirilir).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SINIFLAR = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
N_SPLITS = 20
# Ayni cekimin farkli lesion_id ile etiketlenmis kopyalari -> ayni gruba zorlanir (V5).
# Kaynak: scripts/yakin_kopya_dogrula.py (pHash=2, NCC_gri_8yon=0.998, NCC_kenar=0.896) + gorsel
# kontrol (K2, 2026-12-01): ISIC_0025226 (HAM_0004919) ve ISIC_0030074 (HAM_0000140) ayni goruntu,
# renk kaymasi farkli; metadata da ayni (40, male, upper extremity, vienna_dias, histo).
GRUP_BIRLESTIR = [("HAM_0004919", "HAM_0000140")]


def gt_oku(yol: Path) -> pd.DataFrame:
    df = pd.read_csv(yol)
    m = df[SINIFLAR].to_numpy()
    assert ((m.sum(1) == 1) & ((m == 0) | (m == 1)).all(1)).all(), f"tek-sicak degil: {yol}"
    return pd.DataFrame({"image_id": df["image"], "label": [SINIFLAR[i] for i in m.argmax(1)],
                         "label_idx": m.argmax(1)})


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-oran", type=float, default=0.15)
    a = ap.parse_args()
    kok = Path(a.veri)
    acik, raw, out = kok / "isic2018", kok / "raw", kok / "splits"
    out.mkdir(exist_ok=True)
    k_val = round(a.val_oran * N_SPLITS)
    assert abs(k_val / N_SPLITS - a.val_oran) < 1e-9, "val-oran 1/20'nin kati olmali"

    # ---------- resmi training + metadata
    tr = gt_oku(acik / "ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv")
    lg = pd.read_csv(raw / "ISIC2018_Task3_Training_LesionGroupings.csv").rename(columns={"image": "image_id"})
    meta = pd.read_csv(raw / "HAM10000_metadata.csv")
    tr = tr.merge(lg, on="image_id", how="left", validate="1:1")
    tr = tr.merge(meta[["image_id", "dx", "dx_type", "age", "sex", "localization", "dataset"]],
                  on="image_id", how="left", validate="1:1")
    assert tr.lesion_id.notna().all(), "lesion_id eksik"
    assert (tr.dx.str.upper() == tr.label).all(), "GT ile HAM10000 dx uyusmuyor"
    tr = tr.drop(columns=["dx"])
    tr["yol"] = "ISIC2018_Task3_Training_Input/" + tr.image_id + ".jpg"
    tr = tr.sort_values("image_id").reset_index(drop=True)

    birles = {b: a_ for a_, b in GRUP_BIRLESTIR}
    tr["grup_id"] = tr.lesion_id.map(lambda x: birles.get(x, x))
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=a.seed)
    kat = np.full(len(tr), -1)
    for f, (_, te) in enumerate(sgkf.split(tr, tr.label_idx, groups=tr.grup_id)):
        kat[te] = f
    tr["kat20"] = kat
    is_val = tr.kat20 < k_val
    assert not (set(tr[is_val].lesion_id) & set(tr[~is_val].lesion_id)), "lezyon sizintisi"
    assert not (set(tr[is_val].grup_id) & set(tr[~is_val].grup_id)), "grup sizintisi"

    kolon = ["image_id", "label", "label_idx", "lesion_id", "grup_id", "diagnosis_confirm_type", "dx_type",
             "age", "sex", "localization", "dataset", "yol"]
    tr[~is_val][kolon].to_csv(out / "train.csv", index=False, lineterminator="\n")
    tr[is_val][kolon].to_csv(out / "val.csv", index=False, lineterminator="\n")

    # ---------- resmi validation (metadata yayimlanmamis -> bos kolonlar)
    rv = gt_oku(acik / "ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv")
    for c in kolon:
        if c not in rv:
            rv[c] = pd.NA
    rv["yol"] = "ISIC2018_Task3_Validation_Input/" + rv.image_id + ".jpg"
    rv.sort_values("image_id")[kolon].to_csv(out / "resmi_val.csv", index=False, lineterminator="\n")

    # ---------- resmi test (KILITLI)
    te = gt_oku(acik / "ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv")
    tm = pd.read_csv(raw / "Dataverse_ISIC2018_Task3_Test_GroundTruth.csv")
    te = te.merge(tm[["image_id", "lesion_id", "dx", "dx_type", "age", "sex", "localization", "dataset"]],
                  on="image_id", how="left", validate="1:1")
    assert (te.dx.str.upper() == te.label).all(), "test GT ile Dataverse dx uyusmuyor"
    te = te.drop(columns=["dx"])
    te["diagnosis_confirm_type"] = pd.NA
    te["grup_id"] = te.lesion_id
    te["yol"] = "ISIC2018_Task3_Test_Input/" + te.image_id + ".jpg"
    te.sort_values("image_id")[kolon].to_csv(out / "test.csv", index=False, lineterminator="\n")
    (out / "TEST_KILITLI.txt").write_text(
        "test.csv KILITLI -- K5'e (kilitli test degerlendirmesi) kadar hicbir kosum okumaz.\n"
        "Model secimi, HP aramasi, erken durdurma: yalniz val.csv. Ikincil rapor: resmi_val.csv.\n",
        encoding="utf-8")

    # ---------- ozet + sabitleme
    def say(df: pd.DataFrame) -> dict:
        return {"n": int(len(df)), "lezyon": int(df.lesion_id.nunique()) if df.lesion_id.notna().any() else None,
                "sinif": {c: int((df.label == c).sum()) for c in SINIFLAR}}

    trn, vl = tr[~is_val], tr[is_val]
    ozet = {
        "seed": a.seed, "yontem": f"sklearn {__import__('sklearn').__version__} StratifiedGroupKFold("
                                  f"n_splits={N_SPLITS}, shuffle=True, random_state={a.seed}); "
                                  f"val = katlar 0..{k_val - 1} ({k_val}/{N_SPLITS} = {a.val_oran:.0%}); "
                                  "grup = lesion_id (ISIC2018_Task3_Training_LesionGroupings.csv) + GRUP_BIRLESTIR; "
                                  "tabaka = 7 sinif",
        "val_oran_hedef": a.val_oran, "val_oran_gercek": round(len(vl) / len(tr), 4),
        "train": say(trn), "val": say(vl), "resmi_val": say(rv), "test": say(te),
        "grup_birlestir": GRUP_BIRLESTIR, "grup_sayisi_train_toplam": int(tr.grup_id.nunique()),
        "test_kilitli": True, "lezyon_train∩val": len(set(trn.lesion_id) & set(vl.lesion_id)),
        "val_sinif_orani_vs_train": {c: round(float((vl.label == c).mean() / (trn.label == c).mean()), 3)
                                     for c in SINIFLAR},
        "dosyalar": {p: sha(out / p) for p in ["train.csv", "val.csv", "resmi_val.csv", "test.csv"]},
        "image_ids": {"val": sorted(vl.image_id.tolist())},
    }
    (out / f"isic2018_seed{a.seed}.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print(json.dumps({k: v for k, v in ozet.items() if k != "image_ids"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
