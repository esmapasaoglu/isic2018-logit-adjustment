#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h05-abl-a-onbellek384-img224/kos.py — H05 ABLASYON (a) "onbellek-kontrol kolu" (hipotezler/H05.md "Ablasyon plani (a)";
okuma kurali hipotezler/SIRALAMA.md "Tur 3 / A(a)"). KART DEGIL, karar uretmez (E1/E2/E3 etiketi).

Kol K = h01-la-kayip komutu AYNEN (--loss la_tau1, --img 224, b32, Adam 1e-4 sabit, 20 ep, RRC/flip/CJ 0.2)
        + `--onbellek <...>/onbellek_384` (kisa kenar 384, 512x384 kaynak).
  K - H01  = "kaynak ayrintisi" etkisi (yalniz onbellek degisir);
  H05 - K  = "cozunurluk" etkisi (yalniz --img 224 -> 384 degisir).

Uygulama (SIRALAMA A(a) "Uygulama"):
  * varyantlar/h01-la-kayip/kos.py (la_tau1 kaydi) ve varyantlar/h05-cozunurluk-384/kos.py (yalniz onbellek_denetle:
    kisa kenar 384, [512, 384], tamam; ve _bellek_yaz) MODUL olarak yuklenir — kopya yok; H05.main() CAGRILMAZ
    (o --img 384 zorunlu kilar).
  * `--img 224` argv'de ACIKCA ve 224 olmali (384 verilirse kol H05'e donusur -> SystemExit); --loss la_tau1,
    aug=standart, sampler=yok, zamanlayici=sabit (H01 ile ayni) zorunlu; onbellek 384 zorunlu (256 -> kol H01'e
    donusur -> SystemExit).
  * R.main() `_bellek_yaz` finally sarmaliyla cagrilir (bellek_meta.json `varyant` = h05-abl-a-onbellek384-img224).
Yeni kayit/kanca YOK; scripts/rakip_kos.py, scripts/onbellek_olustur.py ve rakip/ DEGISTIRILMEZ.

Kosum (WS kokunden; H01 argumanlari + --onbellek 384 + --img 224):
    python varyantlar/h05-abl-a-onbellek384-img224/kos.py <H01 argumanlari; --onbellek .../onbellek_384> --img 224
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

H05_YOL = WS / "varyantlar" / "h05-cozunurluk-384" / "kos.py"
VARYANT = "h05-abl-a-onbellek384-img224"
IMG = 224


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


H05 = modul_yukle("h05_cozunurluk_384_kos", H05_YOL)  # import aninda H01'i (h01_la_kayip_kos) da yukler
H01 = H05.H01
if R.KAYIPLAR.get(H01.KAYIP_ADI) is not H01.kayip_la_tau1:
    raise SystemExit("HATA: H01 kaybi rakip_kos.KAYIPLAR'a kaydolmadi (farkli rakip_kos modulu?)")


def _bellek_yaz(rd, durum, hata=None):
    H05._bellek_yaz(rd, durum, hata)
    if not rd:
        return
    p = Path(rd) / "bellek_meta.json"
    try:
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))
            v["varyant"] = VARYANT
            v["kaydi_yazan"] = "h05-cozunurluk-384/kos.py:_bellek_yaz (varyant alani abl-a sarmalayicisinca duzeltildi)"
            R.atomik_json(p, v)
    except Exception as e:
        print(f"[abl-a] UYARI: bellek_meta varyant alani duzeltilemedi: {e}")


def main():
    argv = sys.argv[1:]
    a = R.arguman_ayristir(argv)  # yalniz denetim icin (R.main ayni argv'yi yeniden ayristirir)
    if "--img" not in argv or a.img != IMG:
        raise SystemExit(f"HATA: abl-a kolu '--img {IMG}' ile ACIKCA cagrilmali (verilen {a.img}; 384 = H05'in kendisi)")
    if a.loss != H01.KAYIP_ADI:
        raise SystemExit(f"HATA: abl-a kolu H01 komutudur: '--loss {H01.KAYIP_ADI}' zorunlu")
    if a.aug != "standart" or a.sampler != "yok" or a.zamanlayici != "sabit" or a.isinma_epoch:
        raise SystemExit(f"HATA: abl-a kolu yalniz onbellegi degistirir (aug={a.aug}, sampler={a.sampler}, "
                         f"zamanlayici={a.zamanlayici}, isinma={a.isinma_epoch})")
    H05.onbellek_denetle(a.onbellek)  # kisa kenar 384 / [512, 384] / tamam degilse SystemExit
    print(f"[abl-a] kol: H01 la_tau1 + onbellek {a.onbellek} (kisa kenar 384) + --img {a.img} "
          f"(H05 ablasyon (a); karar uretmez)")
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
