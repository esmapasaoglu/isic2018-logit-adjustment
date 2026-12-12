#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h02-tersfrekans-ce/kos.py — H02 varyant kosucusu (hipotezler/H02.md).

Ebeveynden (baseline) TEK fark: nn.CrossEntropyLoss() -> nn.CrossEntropyLoss(weight=w),
    w_c = N / (K * n_c)   (k=1 ters-frekans; N = sum n, K = 7; n_c = rakip_kos `sinif_sayilari`)
PyTorch varsayilani reduction="mean" (agirlik-normalize ortalama). n_c yalniz `tr`'den (train.csv satirlari;
dumanda onun tabakali alt kumesi) sayilir. Ornekleme, logit, degerlendirme ebeveynle ayni.

Uygulama: `rakip_kos.KAYIPLAR["ce_tersfrekans"]` kaydi + `rakip_kos.main()`. rakip_kos.py / rakip/ DEGISTIRILMEZ.
Kosum (WS kokunden): python varyantlar/h02-tersfrekans-ce/kos.py <ebeveyn argumanlari> --loss ce_tersfrekans
Ek cikti: {RUN_DIR}/kayip_meta.json (sinif sayilari ve agirlik vektoru; rakip_config.json'a girmedigi icin).
"""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

KAYIP_ADI = "ce_tersfrekans"


def tersfrekans_agirlik(sinif_sayilari):
    n = [int(c) for c in sinif_sayilari]
    if any(c <= 0 for c in n):
        raise SystemExit(f"HATA: sifir sayimli sinif var {n} — ters-frekans agirligi tanimsiz")
    N, K = sum(n), len(n)
    return [N / (K * c) for c in n]


def kayip_ce_tersfrekans(args, sinif_sayilari):
    import torch
    import torch.nn as nn
    w = tersfrekans_agirlik(sinif_sayilari)
    meta = {"varyant": "h02-tersfrekans-ce", "kayip": KAYIP_ADI, "formul": "w_c = N/(K*n_c), reduction=mean",
            "kaynak": "rakip_kos.sinif_sayilari (yalniz train.csv satirlari / alt kumesi)",
            "n_train": sum(sinif_sayilari), "sinif_sayilari": dict(zip(R.SINIFLAR, sinif_sayilari)),
            "agirlik": dict(zip(R.SINIFLAR, w))}
    print(f"[h02] kayip: CE(weight=w)  w={ {k: round(v, 4) for k, v in meta['agirlik'].items()} }")
    if getattr(args, "run_dir", None):
        R.atomik_json(Path(args.run_dir) / "kayip_meta.json", meta)
    return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))


R.KAYIPLAR[KAYIP_ADI] = kayip_ce_tersfrekans


def main():
    if "--loss" not in sys.argv or sys.argv[sys.argv.index("--loss") + 1] != KAYIP_ADI:
        raise SystemExit(f"HATA: h02 kosucusu '--loss {KAYIP_ADI}' ile cagrilmali (aksi halde ebeveyn kosulur — plasebo)")
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
