#!/usr/bin/env python
"""ISIC 2018 Task 3 -- butunluk + dagilim + sizinti denetimi (K2, V2/V5).

    python veri_denetim.py --veri WS/data

Okur : <veri>/isic2018/ (acilmis zip'ler), <veri>/raw/*.csv
Yazar: <veri>/denetim/denetim.json            -- tum sayilar
       <veri>/denetim/phash_ciftler.csv        -- esik altindaki pHash ciftleri (capraz split + train ici)
       <veri>/denetim/goruntu_listesi.csv      -- her goruntu: split, boyut, w, h, mod, sha256, phash, dhash

Test kumesi yalniz istatistik icin okunur (sayim, cozunurluk, hash); modelle/egitimle temas yok.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

SINIFLAR = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
SPLITLER = {
    "train": ("ISIC2018_Task3_Training_Input", "ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv"),
    "val": ("ISIC2018_Task3_Validation_Input", "ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv"),
    "test": ("ISIC2018_Task3_Test_Input", "ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv"),
}
ESIKLER = [0, 2, 4, 6, 8, 10]
KAYIT_ESIGI = 10  # bu esige kadar olan ciftler CSV'ye yazilir


def gt_oku(yol: Path) -> pd.DataFrame:
    df = pd.read_csv(yol)
    m = df[SINIFLAR].to_numpy()
    tek_sicak = bool(((m == 0) | (m == 1)).all() and (m.sum(1) == 1).all())
    df["label"] = [SINIFLAR[i] for i in m.argmax(1)]
    df.attrs["tek_sicak"] = tek_sicak
    return df.rename(columns={"image": "image_id"})[["image_id", "label"]]


def goruntu_tara(klasor: Path, split: str) -> tuple[list[dict], dict]:
    kayit, diger = [], []
    for p in sorted(klasor.iterdir()):
        if p.suffix.lower() != ".jpg":
            diger.append(p.name)
            continue
        r = {"split": split, "image_id": p.stem, "bayt": p.stat().st_size, "okunabilir": True}
        veri = p.read_bytes()
        r["sha256"] = hashlib.sha256(veri).hexdigest()
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()  # kesik (truncated) JPEG'i yakalar
                r["w"], r["h"], r["mod"] = im.width, im.height, im.mode
                r["phash"] = str(imagehash.phash(im))
                r["dhash"] = str(imagehash.dhash(im))
        except Exception as e:  # noqa: BLE001
            r["okunabilir"] = False
            r["hata"] = repr(e)[:200]
        kayit.append(r)
    return kayit, {"jpg_olmayan_dosyalar": diger}


def hex2u64(s: pd.Series) -> np.ndarray:
    return np.array([int(h, 16) for h in s], dtype=np.uint64)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.bitwise_count(a[:, None] ^ b[None, :]).astype(np.uint8)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    a = ap.parse_args()
    kok = Path(a.veri)
    acik, raw = kok / "isic2018", kok / "raw"
    cikis = kok / "denetim"
    cikis.mkdir(exist_ok=True)
    J: dict = {"siniflar": SINIFLAR}

    # ---- GT + goruntu taramasi
    gt, tum = {}, []
    for s, (kl, gtp) in SPLITLER.items():
        g = gt_oku(acik / gtp)
        gt[s] = g
        kayit, ek = goruntu_tara(acik / kl, s)
        tum += kayit
        ids_img = {r["image_id"] for r in kayit}
        ids_gt = set(g.image_id)
        J[s] = {
            "gt_satir": len(g), "gt_tek_sicak": g.attrs["tek_sicak"],
            "gt_tekrarli_id": int(g.image_id.duplicated().sum()),
            "jpg_sayisi": len(kayit), "jpg_toplam_bayt": int(sum(r["bayt"] for r in kayit)),
            "jpg_olmayan_dosyalar": ek["jpg_olmayan_dosyalar"],
            "okunamayan": [r["image_id"] for r in kayit if not r["okunabilir"]],
            "gt_var_goruntu_yok": sorted(ids_gt - ids_img), "goruntu_var_gt_yok": sorted(ids_img - ids_gt),
            "sinif_sayilari": {c: int((g.label == c).sum()) for c in SINIFLAR},
        }
        sc = J[s]["sinif_sayilari"]
        J[s]["dengesizlik_max_min"] = round(max(sc.values()) / max(1, min(sc.values())), 2)
        J[s]["nv_df"] = round(sc["NV"] / max(1, sc["DF"]), 2)
        ok = [r for r in kayit if r["okunabilir"]]
        J[s]["cozunurluk"] = {f"{w}x{h}": n for (w, h), n in Counter((r["w"], r["h"]) for r in ok).most_common()}
        J[s]["renk_modu"] = dict(Counter(r["mod"] for r in ok))
        print(s, J[s]["jpg_sayisi"], "goruntu, okunamayan:", len(J[s]["okunamayan"]), flush=True)

    df = pd.DataFrame(tum)
    df.drop(columns=[c for c in ["okunabilir", "hata"] if c in df and df[c].isna().all()], errors="ignore") \
      .to_csv(cikis / "goruntu_listesi.csv", index=False)

    # ---- (a) id cakismasi
    ids = {s: set(gt[s].image_id) for s in gt}
    J["sizinti_id"] = {
        "train∩val": len(ids["train"] & ids["val"]), "train∩test": len(ids["train"] & ids["test"]),
        "val∩test": len(ids["val"] & ids["test"]),
    }
    # bayt-duzeyi (sha256) birebir kopya
    sha_split = df.groupby("sha256").split.agg(list)
    J["sizinti_sha256"] = {
        "ayni_split_icinde_kopya_grubu": int(sum(1 for v in sha_split if len(v) > 1 and len(set(v)) == 1)),
        "splitler_arasi_kopya_grubu": int(sum(1 for v in sha_split if len(set(v)) > 1)),
    }

    # ---- (b) lezyon gruplamasi
    lg = pd.read_csv(raw / "ISIC2018_Task3_Training_LesionGroupings.csv").rename(columns={"image": "image_id"})
    meta = pd.read_csv(raw / "HAM10000_metadata.csv")
    tr = gt["train"].merge(lg, on="image_id", how="left").merge(
        meta[["image_id", "lesion_id", "dx"]].rename(columns={"lesion_id": "lesion_id_ham"}), on="image_id", how="left")
    lez = tr.groupby("lesion_id").image_id.count()
    lez_lbl = tr.groupby("lesion_id").label.nunique()
    J["lezyon_train"] = {
        "goruntu": len(tr), "lezyon_id_eksik": int(tr.lesion_id.isna().sum()),
        "lezyon": int(lez.size), "coklu_goruntulu_lezyon": int((lez > 1).sum()),
        "coklu_lezyondaki_goruntu": int(lez[lez > 1].sum()),
        "tek_goruntulu_lezyon": int((lez == 1).sum()),
        "lezyon_basina_goruntu_dagilimi": {int(k): int(v) for k, v in lez.value_counts().sort_index().items()},
        "etiketi_tutarsiz_lezyon": int((lez_lbl > 1).sum()),
        "lesiongroupings_vs_ham10000_lesion_id_uyusmazligi": int((tr.lesion_id != tr.lesion_id_ham).sum()),
        "gt_vs_ham10000_dx_uyusmazligi": int((tr.label != tr.dx.str.upper()).sum()),
        "ham10000_metadata_satir": len(meta),
        "sinif_bazinda_lezyon": {c: int(tr[tr.label == c].lesion_id.nunique()) for c in SINIFLAR},
    }
    # test lezyonlari (Dataverse test GT meta: HAMTEST_* id'leri) -- yalniz sayim
    tm = pd.read_csv(raw / "Dataverse_ISIC2018_Task3_Test_GroundTruth.csv")
    tl = tm.groupby("lesion_id").image_id.count()
    J["lezyon_test"] = {
        "satir": len(tm), "lezyon": int(tl.size), "coklu_goruntulu_lezyon": int((tl > 1).sum()),
        "coklu_lezyondaki_goruntu": int(tl[tl > 1].sum()),
        "resmi_test_gt_ile_id_uyumu": int(len(set(tm.image_id) & ids["test"])),
        "dx_uyusmazligi": int((tm.merge(gt["test"], on="image_id").pipe(lambda d: d.dx.str.upper() != d.label)).sum()),
        "lesion_id_train_ile_ortak": int(len(set(tm.lesion_id) & set(tr.lesion_id))),
    }

    # ---- (c) pHash yakin-kopya
    ok = df[df.get("okunabilir", True) == True].copy()  # noqa: E712
    ok["p"] = list(hex2u64(ok.phash))
    ok["d"] = list(hex2u64(ok.dhash))
    P = {s: ok[ok.split == s] for s in SPLITLER}
    ciftler = []
    J["phash"] = {"hash": "imagehash.phash 64-bit (hash_size=8, DCT 32x32), Hamming mesafesi",
                  "dogrulama": "dHash (64-bit) mesafesi ayni ciftte raporlanir", "esikler": ESIKLER}

    def tara(s1: str, s2: str, ayni: bool) -> dict:
        A, B = P[s1], P[s2]
        pa, pb = np.array(A.p.tolist(), dtype=np.uint64), np.array(B.p.tolist(), dtype=np.uint64)
        da, db = np.array(A.d.tolist(), dtype=np.uint64), np.array(B.d.tolist(), dtype=np.uint64)
        sayac = Counter()
        min_mesafe = []
        for i0 in range(0, len(pa), 512):
            H = hamming(pa[i0:i0 + 512], pb)
            if ayni:
                ii = np.arange(i0, min(i0 + 512, len(pa)))
                H[ii - i0, :] = np.where(np.arange(len(pb))[None, :] <= ii[:, None], 255, H[ii - i0, :])
            min_mesafe += H.min(1).tolist()
            for t in ESIKLER:
                sayac[t] += int((H <= t).sum())
            r, c = np.nonzero(H <= KAYIT_ESIGI)
            for x, y in zip(r, c):
                ia, ib = A.iloc[i0 + x], B.iloc[y]
                ciftler.append({"split_a": s1, "image_a": ia.image_id, "split_b": s2, "image_b": ib.image_id,
                                "phash_mesafe": int(H[x, y]),
                                "dhash_mesafe": int(np.bitwise_count(da[i0 + x] ^ db[y]))})
        mm = np.array(min_mesafe)
        return {"cift_sayisi_esik": {str(t): sayac[t] for t in ESIKLER},
                f"{s1}_goruntusu_en_yakin_{s2}_mesafe_min": int(mm.min()) if len(mm) else None,
                f"{s1}_goruntusu_en_yakin_{s2}_mesafe_medyan": float(np.median(mm)) if len(mm) else None,
                "en_yakin_mesafe<=8_olan_goruntu": int((mm <= 8).sum())}

    J["phash"]["val_vs_train"] = tara("val", "train", False)
    J["phash"]["test_vs_train"] = tara("test", "train", False)
    J["phash"]["test_vs_val"] = tara("test", "val", False)
    print("capraz pHash bitti", flush=True)
    J["phash"]["train_ici"] = tara("train", "train", True)
    print("train ici pHash bitti", flush=True)

    cdf = pd.DataFrame(ciftler)
    if len(cdf):
        lzm = dict(zip(tr.image_id, tr.lesion_id))
        cdf["lesion_a"] = cdf.image_a.map(lzm)
        cdf["lesion_b"] = cdf.image_b.map(lzm)
        cdf["ayni_lezyon"] = (cdf.split_a == "train") & (cdf.split_b == "train") & (cdf.lesion_a == cdf.lesion_b)
        lbl = {s: dict(zip(gt[s].image_id, gt[s].label)) for s in gt}
        cdf["label_a"] = [lbl[s][i] for s, i in zip(cdf.split_a, cdf.image_a)]
        cdf["label_b"] = [lbl[s][i] for s, i in zip(cdf.split_b, cdf.image_b)]
        ti = cdf[(cdf.split_a == "train") & (cdf.split_b == "train")]
        J["phash"]["train_ici"]["esik_bazinda_farkli_lezyon_cifti"] = {
            str(t): int(((ti.phash_mesafe <= t) & ~ti.ayni_lezyon).sum()) for t in ESIKLER}
        J["phash"]["train_ici"]["esik_bazinda_ayni_lezyon_cifti"] = {
            str(t): int(((ti.phash_mesafe <= t) & ti.ayni_lezyon).sum()) for t in ESIKLER}
        J["phash"]["train_ici"]["ayni_lezyon_cifti_toplam"] = int(
            sum(n * (n - 1) // 2 for n in tr.groupby("lesion_id").size()))
    cdf.to_csv(cikis / "phash_ciftler.csv", index=False)
    (cikis / "denetim.json").write_text(json.dumps(J, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: J[k] for k in ["sizinti_id", "sizinti_sha256", "lezyon_train", "lezyon_test"]},
                     indent=1, ensure_ascii=False))
    print(json.dumps(J["phash"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
