#!/usr/bin/env python
"""pHash adaylarini piksel duzeyinde dogrular (K2, V5c).

    python yakin_kopya_dogrula.py --veri WS/data [--phash-esik 10]

pHash dermoskopide ozgul degildir (benzer yerlesimli, dusuk dokulu goruntuler carpisir). Bu betik
veri_denetim.py'nin yazdigi denetim/phash_ciftler.csv'deki adaylar icin:
  ncc_gri  : 96x72 gri kucuk resimlerde normalize capraz korelasyon (Pearson)
  ncc_flip : ayni, b'nin 8 yonelimi (4 dondurme x yatay ayna) icindeki en buyuk NCC
  mad_rgb  : 96x72 RGB kucuk resimlerde ortalama mutlak fark (0-255)
hesaplar ve denetim/yakin_kopya.json + denetim/phash_ciftler_dogrulanmis.csv yazar.
Test goruntuleri yalniz bu istatistik icin okunur.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KLASOR = {"train": "ISIC2018_Task3_Training_Input", "val": "ISIC2018_Task3_Validation_Input",
          "test": "ISIC2018_Task3_Test_Input"}
NCC_ESIKLER = [0.90, 0.95, 0.98]
KENAR_ESIKLER = [0.3, 0.5, 0.7, 0.9]


def kucuk(acik: Path, split: str, iid: str) -> np.ndarray:
    with Image.open(acik / KLASOR[split] / f"{iid}.jpg") as im:
        return np.asarray(im.convert("RGB").resize((96, 72), Image.BILINEAR), dtype=np.float32)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def yonelimler(g: np.ndarray):
    for k in range(4):
        r = np.rot90(g, k)
        for x in (r, r[:, ::-1]):
            if x.shape == g.shape:
                yield x


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--phash-esik", type=int, default=10)
    a = ap.parse_args()
    kok = Path(a.veri)
    acik = kok / "isic2018"
    c = pd.read_csv(kok / "denetim/phash_ciftler.csv")
    c = c[c.phash_mesafe <= a.phash_esik].copy()
    onbellek: dict = {}

    def al(s, i):
        if (s, i) not in onbellek:
            onbellek[(s, i)] = kucuk(acik, s, i)
        return onbellek[(s, i)]

    ng, nf, md = [], [], []
    for s1, i1, s2, i2 in zip(c.split_a, c.image_a, c.split_b, c.image_b):
        A, B = al(s1, i1), al(s2, i2)
        ga, gb = A.mean(2), B.mean(2)
        ng.append(ncc(ga, gb))
        nf.append(max(ncc(ga, x) for x in yonelimler(gb)))
        md.append(float(np.abs(A - B).mean()))
    c["ncc_gri"], c["ncc_flip"], c["mad_rgb"] = ng, nf, md

    # Asama 2: gorsel kalibrasyonda (train ici ciftler) dusuk cozunurluklu NCC'nin vinyet/yerlesim
    # nedeniyle farkli lezyonlarda da >=0.98 verebildigi goruldu. Ozgul olcut: 200x150 gri goruntunun
    # gradyan buyuklugu haritalarinda NCC (kil/doku/kenar hizasi), 8 yonelimin en buyugu.
    # Yalniz ncc_flip >= 0.90 ciftleri icin hesaplanir; digerleri NaN.
    def kenar(s, i):
        with Image.open(acik / KLASOR[s] / f"{i}.jpg") as im:
            g = np.asarray(im.convert("L").resize((200, 150), Image.BILINEAR), dtype=np.float32)
        gy, gx = np.gradient(g)
        return np.hypot(gx, gy)

    ke = []
    for s1, i1, s2, i2, nfv in zip(c.split_a, c.image_a, c.split_b, c.image_b, c.ncc_flip):
        if nfv < 0.90:
            ke.append(np.nan)
            continue
        ea, eb = kenar(s1, i1), kenar(s2, i2)
        ke.append(max(ncc(ea, x) for x in yonelimler(eb)))
    c["ncc_kenar"] = ke
    c["tur"] = np.where((c.split_a == "train") & (c.split_b == "train"),
                        np.where(c.ayni_lezyon, "train_ici_ayni_lezyon", "train_ici_farkli_lezyon"),
                        c.split_a + "_vs_" + c.split_b)
    c.sort_values(["tur", "ncc_flip"], ascending=[True, False]).to_csv(
        kok / "denetim/phash_ciftler_dogrulanmis.csv", index=False)

    J = {"aday_kumesi": f"pHash Hamming <= {a.phash_esik}", "olcut": "ncc_flip (96x72 gri, 8 yonelim)",
         "esikler": NCC_ESIKLER, "tur": {}}
    for t, g in c.groupby("tur"):
        J["tur"][t] = {"aday_cift": int(len(g)),
                       **{f"ncc_flip>={e}": int((g.ncc_flip >= e).sum()) for e in NCC_ESIKLER},
                       **{f"phash<=4_ve_ncc_flip>={e}": int(((g.phash_mesafe <= 4) & (g.ncc_flip >= e)).sum())
                          for e in NCC_ESIKLER},
                       "ncc_flip_max": round(float(g.ncc_flip.max()), 4),
                       "ncc_flip_medyan": round(float(g.ncc_flip.median()), 4),
                       "ncc_kenar_hesaplanan": int(g.ncc_kenar.notna().sum()),
                       **{f"ncc_kenar>={e}": int((g.ncc_kenar >= e).sum()) for e in KENAR_ESIKLER},
                       "ncc_kenar_max": None if g.ncc_kenar.isna().all() else round(float(g.ncc_kenar.max()), 4),
                       "ncc_kenar_medyan": None if g.ncc_kenar.isna().all() else round(float(g.ncc_kenar.median()), 4)}
    (kok / "denetim/yakin_kopya.json").write_text(json.dumps(J, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(J, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
