#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h01-la-kayip/kos.py — H01 varyant kosucusu (hipotezler/H01.md).

Ebeveynden (baseline, scripts/rakip_kos.py varsayilanlari) TEK fark: egitim kaybi
    CE(z, y)  ->  CE(z + tau * log(pi), y),  tau = 1 (sabit),  pi = sinif_sayilari / sum
(Menon ve ark. 2021, "logit-adjusted loss"). pi, rakip_kos.py'nin `sinif_sayilari` listesinden gelir;
o liste yalniz `tr` (data/splits/train.csv satirlari; dumanda onun tabakali alt kumesi) uzerinden sayilir.
Degerlendirme yolu (rakip_kos.tahmin_et: p = softmax(model(x))) kayip fonksiyonunu KULLANMAZ -> cikarimda
ham z, ek ayar YOK.

Uygulama: scripts/ sys.path'e eklenir, `rakip_kos.KAYIPLAR["la_tau1"]` kaydedilir, `rakip_kos.main()` cagrilir.
scripts/rakip_kos.py ve rakip/ DEGISTIRILMEZ. Yeni argparse argumani YOK (tau kayit adinda sabit).

Kosum (WS kokunden; ebeveynle ayni argumanlar + tek arguman):
    python varyantlar/h01-la-kayip/kos.py <ebeveyn argumanlari> --loss la_tau1
Ek cikti: {RUN_DIR}/kayip_meta.json (sinif sayilari, pi, log pi, tau) — Ince-le listesi (iii) icin.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

KAYIP_ADI = "la_tau1"
TAU = 1.0


def _kayip_sinifi():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class KayipLA(nn.Module):
        """Logit-ayarli CE: forward(z, y) = CE(z + tau*log_pi, y). log_pi tampon (buffer) -> .to(cihaz) ile tasinir."""

        def __init__(self, sinif_sayilari, tau: float = 1.0):
            super().__init__()
            n = torch.tensor([float(c) for c in sinif_sayilari], dtype=torch.float64)
            if (n <= 0).any():
                raise SystemExit(f"HATA: sifir sayimli sinif var {list(sinif_sayilari)} — log(pi) tanimsiz")
            self.tau = float(tau)
            self.register_buffer("log_pi", torch.log(n / n.sum()).to(torch.float32))

        def forward(self, z, y):
            return F.cross_entropy(z + self.tau * self.log_pi, y)

        def extra_repr(self):
            return f"tau={self.tau}, log_pi={[round(float(v), 5) for v in self.log_pi]}"

    return KayipLA


def kayip_la_tau1(args, sinif_sayilari):
    KayipLA = _kayip_sinifi()
    m = KayipLA(sinif_sayilari, tau=TAU)
    toplam = sum(sinif_sayilari)
    meta = {"varyant": "h01-la-kayip", "kayip": KAYIP_ADI, "tau": TAU,
            "kaynak": "rakip_kos.sinif_sayilari (yalniz train.csv satirlari / alt kumesi)",
            "n_train": toplam, "sinif_sayilari": dict(zip(R.SINIFLAR, sinif_sayilari)),
            "pi": dict(zip(R.SINIFLAR, [c / toplam for c in sinif_sayilari])),
            "log_pi": dict(zip(R.SINIFLAR, [math.log(c / toplam) for c in sinif_sayilari])),
            "cikarim": "ham z (rakip_kos.tahmin_et softmax(model(x))); kayip degerlendirmede kullanilmaz"}
    print(f"[h01] kayip: CE(z + {TAU}*log pi, y)  pi(train)={ {k: round(v, 5) for k, v in meta['pi'].items()} }")
    if getattr(args, "run_dir", None):
        R.atomik_json(Path(args.run_dir) / "kayip_meta.json", meta)
    return m


R.KAYIPLAR[KAYIP_ADI] = kayip_la_tau1


def main():
    if "--loss" not in sys.argv or sys.argv[sys.argv.index("--loss") + 1] != KAYIP_ADI:
        raise SystemExit(f"HATA: h01 kosucusu '--loss {KAYIP_ADI}' ile cagrilmali (aksi halde ebeveyn kosulur — plasebo)")
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
