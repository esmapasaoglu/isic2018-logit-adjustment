#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h03-dengeli-ornekleme/kos.py — H03 varyant kosucusu (hipotezler/H03.md).

Ebeveynden (baseline) TEK fark: egitim DataLoader'i shuffle=True ->
    WeightedRandomSampler(ornek agirligi w_i = 1/n_{y_i}, num_samples = len(train), replacement=True,
                          generator = rakip_kos'un seed'li g'si)
n_c yalniz `satirlar` (= rakip_kos `tr`, train.csv satirlari; dumanda onun alt kumesi) uzerinden sayilir.
Epoch basina iterasyon sayisi ayni (ceil(len/32)); kayip (duz CE), artirma, degerlendirme ebeveynle ayni.
rakip_kos.py:463 ornekleyici dondugunde shuffle=False yapar.

Gozlem (davranisi degistirmez): her epoch'ta cekilen indekslerin sinif histogrami log'a basilir ve
{RUN_DIR}/ornekleyici_hist.csv'ye eklenir (kart "deney-yurutucu notu": tam veride beklenen ~1 216/sinif).
Histogram, ust sinifin __iter__ ciktisi listeye alinarak sayilir; ayni generator ayni sirayla tuketilir.

Uygulama: `rakip_kos.ORNEKLEYICILER["sinif_dengeli"]` kaydi + `rakip_kos.main()`. rakip_kos.py / rakip/ DEGISTIRILMEZ.
Kosum (WS kokunden): python varyantlar/h03-dengeli-ornekleme/kos.py <ebeveyn argumanlari> --sampler sinif_dengeli
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

ORNEKLEYICI_ADI = "sinif_dengeli"


def ornek_agirliklari(satirlar):
    etiket = [int(r["label_idx"]) for r in satirlar]
    n = Counter(etiket)
    return [1.0 / n[y] for y in etiket], etiket, n


def _sinif(etiket, hist_yol):
    import torch

    class GozlemliDengeliOrnekleyici(torch.utils.data.WeightedRandomSampler):
        """WeightedRandomSampler + epoch basina sinif histogrami kaydi (ornekleme ayni)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._etiket = etiket
            self._epoch = 0
            self._hist_yol = hist_yol

        def __iter__(self):
            idx = list(super().__iter__())
            self._epoch += 1
            say = Counter(self._etiket[i] for i in idx)
            h = [say.get(k, 0) for k in range(len(R.SINIFLAR))]
            print(f"[h03] epoch {self._epoch} ornekleyici sinif histogrami: {dict(zip(R.SINIFLAR, h))} "
                  f"(toplam {len(idx)}, ilk 5 indeks {idx[:5]})")
            if self._hist_yol is not None:
                yeni = not self._hist_yol.exists()
                with open(self._hist_yol, "a", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    if yeni:
                        w.writerow(["epoch"] + R.SINIFLAR + ["toplam", "ilk5"])
                    w.writerow([self._epoch] + h + [len(idx), " ".join(map(str, idx[:5]))])
            return iter(idx)

    return GozlemliDengeliOrnekleyici


def ornekleyici_sinif_dengeli(args, satirlar, generator):
    import torch
    w, etiket, n = ornek_agirliklari(satirlar)
    rd = getattr(args, "run_dir", None)
    hist_yol = (Path(rd) / "ornekleyici_hist.csv") if rd else None
    if rd:
        R.atomik_json(Path(rd) / "ornekleyici_meta.json", {
            "varyant": "h03-dengeli-ornekleme", "ornekleyici": ORNEKLEYICI_ADI,
            "formul": "w_i = 1/n_{y_i}, num_samples=len(train), replacement=True, generator=rakip_kos g (seed)",
            "kaynak": "rakip_kos tr satirlari (yalniz train.csv / alt kumesi)",
            "n_train": len(satirlar), "sinif_sayilari": {R.SINIFLAR[k]: n.get(k, 0) for k in range(len(R.SINIFLAR))},
            "beklenen_sinif_basina": len(satirlar) / len(n)})
    print(f"[h03] WeightedRandomSampler: n_c={ {R.SINIFLAR[k]: n[k] for k in sorted(n)} } "
          f"num_samples={len(satirlar)} replacement=True (seed'li generator)")
    Ornekleyici = _sinif(etiket, hist_yol)
    return Ornekleyici(torch.tensor(w, dtype=torch.double), num_samples=len(satirlar), replacement=True,
                  generator=generator)


R.ORNEKLEYICILER[ORNEKLEYICI_ADI] = ornekleyici_sinif_dengeli


def main():
    if "--sampler" not in sys.argv or sys.argv[sys.argv.index("--sampler") + 1] != ORNEKLEYICI_ADI:
        raise SystemExit(f"HATA: h03 kosucusu '--sampler {ORNEKLEYICI_ADI}' ile cagrilmali "
                         f"(aksi halde ebeveyn kosulur — plasebo)")
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
