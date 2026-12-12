#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h08b-geometrik-ra-224/kos.py — H08b varyant kosucusu (hipotezler/H08b.md "Uygulama notu").

Ebeveyn: K = h05-abl-a-onbellek384-img224 (LA-kayip tau=1 + onbellek_384 + --img 224). Ebeveynden TEK fark: egitim
artirma hattina (yalniz train) H08'deki YALNIZ-GEOMETRIK RandAugment eklenir (timm "rand-m9-mstd0.5-inc1", islemler
Rotate/ShearX/ShearY/TranslateXRel/TranslateYRel, n=2), flip'lerden SONRA ve ColorJitter'dan ONCE. aa_params timm
formuluyle args.img'den hesaplanir -> 224'te translate_const = int(224*0.45) = 100 (TranslateXRel/YRel kesirle calisir).

Uygulama:
  * varyantlar/h08-geometrik-ra/kos.py MODUL olarak yuklenir; ondan YALNIZ `artirma_geo_randaug_m9` (import aninda
    R.ARTIRMALAR["geo_randaug_m9"] kaydi) kullanilir — H08'in main()'i CAGRILMAZ (o --img 384 ister).
  * K sarmalayicisi MODUL olarak yuklenir; K'nin main()'i de CAGRILMAZ (o aug == standart sarti koyar). Bu sarmalayici
    K'nin denetimlerini kendisi yapar: --img 224 (acik), --loss la_tau1, sampler=yok, zamanlayici=sabit, isinma 0,
    onbellek 384 / [512, 384] (H05.onbellek_denetle) + `--aug geo_randaug_m9` zorunlu + translate_const == 100.
  * R.main() `_bellek_yaz` finally sarmaliyla cagrilir (bellek_meta.json `varyant` = h08b-geometrik-ra-224);
    artirma_meta.json (H08 fonksiyonunun yazdigi) `varyant` alani da h08b olarak duzeltilir.
scripts/rakip_kos.py, scripts/onbellek_olustur.py, varyantlar/h08-geometrik-ra/kos.py ve rakip/ DEGISTIRILMEZ.

Kosum (WS kokunden; K argumanlari AYNEN + tek arguman):
    python varyantlar/h08b-geometrik-ra-224/kos.py <K argumanlari> --aug geo_randaug_m9
"""
from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

K_YOL = WS / "varyantlar" / "h05-abl-a-onbellek384-img224" / "kos.py"
H08_YOL = WS / "varyantlar" / "h08-geometrik-ra" / "kos.py"
VARYANT = "h08b-geometrik-ra-224"
IMG = 224
TRANSLATE_CONST = 100
DC_B0 = {"interpolation": "bicubic", "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


K = modul_yukle("h05_abl_a_kos", K_YOL)
H08 = modul_yukle("h08_geometrik_ra_kos", H08_YOL)  # R.ARTIRMALAR["geo_randaug_m9"] kaydi (import aninda)
H05, H01 = K.H05, K.H01
ARTIRMA_ADI = H08.ARTIRMA_ADI
if H08.H05 is not H05 or R.KAYIPLAR.get(H01.KAYIP_ADI) is not H01.kayip_la_tau1:
    raise SystemExit("HATA: H05/H01 modulleri ortak degil (farkli rakip_kos modulu?)")
if R.ARTIRMALAR.get(ARTIRMA_ADI) is not H08.artirma_geo_randaug_m9:
    raise SystemExit(f"HATA: R.ARTIRMALAR['{ARTIRMA_ADI}'] H08 fonksiyonu degil")


def _bellek_yaz(rd, durum, hata=None):
    H05._bellek_yaz(rd, durum, hata)
    if not rd:
        return
    for ad, alan in (("bellek_meta.json", "kaydi_yazan"), ("artirma_meta.json", "fonksiyon_kaynagi")):
        p = Path(rd) / ad
        try:
            if p.exists():
                v = json.loads(p.read_text(encoding="utf-8"))
                v["varyant"] = VARYANT
                v[alan] = ("h05-cozunurluk-384/kos.py:_bellek_yaz" if ad == "bellek_meta.json"
                           else "varyantlar/h08-geometrik-ra/kos.py:artirma_geo_randaug_m9") + " (varyant alani h08b sarmalayicisinca duzeltildi)"
                R.atomik_json(p, v)
        except Exception as e:
            print(f"[h08b] UYARI: {ad} varyant alani duzeltilemedi: {e}")


def main():
    argv = sys.argv[1:]
    a = R.arguman_ayristir(argv)  # yalniz denetim icin (R.main ayni argv'yi yeniden ayristirir)
    if a.aug != ARTIRMA_ADI:
        raise SystemExit(f"HATA: h08b '--aug {ARTIRMA_ADI}' ile cagrilmali (aksi halde K kosulur — plasebo)")
    if "--img" not in argv or a.img != IMG:
        raise SystemExit(f"HATA: h08b'nin ebeveyni K: '--img {IMG}' ACIKCA zorunlu (verilen {a.img}; 384 = H08'in kendisi)")
    if a.loss != H01.KAYIP_ADI:
        raise SystemExit(f"HATA: h08b'nin ebeveyni K: '--loss {H01.KAYIP_ADI}' zorunlu")
    if a.sampler != "yok" or a.zamanlayici != "sabit" or a.isinma_epoch or a.rrc_olcek != "0.08,1.0":
        raise SystemExit(f"HATA: h08b yalniz artirma hattini degistirir (sampler={a.sampler}, zamanlayici={a.zamanlayici}, "
                         f"isinma={a.isinma_epoch}, rrc_olcek={a.rrc_olcek})")
    tc = H08.aa_params_timm(a.img, DC_B0)["translate_const"]
    if tc != TRANSLATE_CONST:
        raise SystemExit(f"HATA: translate_const {tc} != {TRANSLATE_CONST} (224 px)")
    H05.onbellek_denetle(a.onbellek)  # kisa kenar 384 / [512, 384] / tamam degilse SystemExit
    print(f"[h08b] kol: K komutu + --aug {ARTIRMA_ADI} (yalniz-geometrik RA m9, 224 px; translate_const={tc})")
    durum, hata = "basladi", None
    try:
        rc = R.main(argv)
        durum = "bitti"
        return rc
    except BaseException as e:
        durum = "hata"
        hata = f"{type(e).__name__}: {e}"
        if not isinstance(e, SystemExit):
            traceback.print_exc()
        raise
    finally:
        _bellek_yaz(a.run_dir, durum, hata)


if __name__ == "__main__":
    sys.exit(main())
