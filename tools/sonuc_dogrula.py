#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sonuc_dogrula.py — yeniden üretilen K5 test istatistiklerini repodaki kayıtlı sonuçlarla karşılaştırır.

Sayısal alanlar göreli toleransla (varsayılan 1e-9) karşılaştırılır: eşleştirilmiş t-testi p-değerleri
scipy sürümleri arasında son ondalık basamakta (~1e-17) farklılaşabilir. Bootstrap GA'ları, Holm sınırları ve
BAcc değerleri bit düzeyinde aynı olmalıdır; metin alanları birebir karşılaştırılır.

Kullanım (deney/ kökünden):
    python scripts/k5_test_analiz.py --mod test --cikti /tmp/k5-test
    python ../tools/sonuc_dogrula.py --beklenen sonuclar/k5-test --uretilen /tmp/k5-test
Çıkış kodu: 0 = birebir (tolerans içinde), 1 = fark var.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys

DOSYALAR = ("karsilastirma", "kol-ozet", "kosum")


def sayi(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def karsilastir(beklenen: str, uretilen: str, rtol: float) -> list[str]:
    a = list(csv.DictReader(open(beklenen, encoding="utf-8")))
    b = list(csv.DictReader(open(uretilen, encoding="utf-8")))
    if len(a) != len(b):
        return [f"satır sayısı farklı: {len(a)} != {len(b)}"]
    farklar = []
    for i, (ra, rb) in enumerate(zip(a, b)):
        for k, va in ra.items():
            vb = rb.get(k)
            fa, fb = sayi(va), sayi(vb or "")
            if fa is not None and fb is not None:
                if not math.isclose(fa, fb, rel_tol=rtol, abs_tol=1e-15):
                    farklar.append(f"satır {i + 1} [{k}]: {va} != {vb}")
            elif va != vb:
                farklar.append(f"satır {i + 1} [{k}]: {va!r} != {vb!r}")
    return farklar


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beklenen", required=True, help="kayıtlı sonuç öneki, örn. sonuclar/k5-test")
    p.add_argument("--uretilen", required=True, help="yeniden üretilen sonuç öneki")
    p.add_argument("--rtol", type=float, default=1e-9)
    a = p.parse_args()
    toplam = 0
    for ad in DOSYALAR:
        farklar = karsilastir(f"{a.beklenen}-{ad}.csv", f"{a.uretilen}-{ad}.csv", a.rtol)
        durum = "BİREBİR" if not farklar else f"{len(farklar)} FARK"
        print(f"k5-test-{ad}.csv: {durum}")
        for f in farklar[:20]:
            print("   ", f)
        toplam += len(farklar)
    return 1 if toplam else 0


if __name__ == "__main__":
    sys.exit(main())
