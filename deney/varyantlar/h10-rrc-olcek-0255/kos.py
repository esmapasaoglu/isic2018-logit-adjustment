#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h10-rrc-olcek-0255/kos.py — H10 varyant kosucusu (hipotezler/H10.md "Uygulama notu").

Ebeveyn: K = h05-abl-a-onbellek384-img224 (LA-kayip tau=1 + onbellek_384 + --img 224). Ebeveynden TEK fark: egitim
RandomResizedCrop alan olceginin alt siniri 0.08 -> 0.255 (`--rrc-olcek 0.255,1.0`; scripts/rakip_kos.py'nin MEVCUT
kancasi -> timm create_transform(scale=...)). 0.255 = 224^2 / (512*384): 384 onbellekte kare RRC kirpmasinin 224'e
buyutulmeye basladigi alan orani (val'de ayarlanmadi; tahlil-tur3 §2c F2).

Uygulama:
  * K sarmalayicisi (varyantlar/h05-abl-a-onbellek384-img224/kos.py) MODUL olarak yuklenir ve onun main()'i CAGRILIR —
    K'nin denetimleri (--img 224 acik, --loss la_tau1, aug=standart, sampler=yok, zamanlayici=sabit, onbellek 384)
    aynen uygulanir. Yeni kayit/kanca/kod YOK.
  * Ek on-denetim (plasebo): argv'de `--rrc-olcek 0.255,1.0` ACIKCA ve tam bu degerle olmali (yoksa K kosulur);
    egitim donusumu dizgesinde `scale=(0.255, 1.0)` yoksa (R.main loglamadan once) kosum durur.
  * bellek_meta.json `varyant` alani h10-rrc-olcek-0255 olarak duzeltilir.
scripts/rakip_kos.py, scripts/onbellek_olustur.py, K sarmalayicisi ve rakip/ DEGISTIRILMEZ.

Kosum (WS kokunden; K argumanlari AYNEN + tek arguman):
    python varyantlar/h10-rrc-olcek-0255/kos.py <K argumanlari> --rrc-olcek 0.255,1.0
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

K_YOL = WS / "varyantlar" / "h05-abl-a-onbellek384-img224" / "kos.py"
VARYANT = "h10-rrc-olcek-0255"
RRC = "0.255,1.0"
SCALE_DIZGE = "scale=(0.255, 1.0)"


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


K = modul_yukle("h05_abl_a_kos", K_YOL)
if R.KAYIPLAR.get(K.H01.KAYIP_ADI) is not K.H01.kayip_la_tau1:
    raise SystemExit("HATA: H01 kaybi rakip_kos.KAYIPLAR'a kaydolmadi (farkli rakip_kos modulu?)")


def rrc_denetle(argv):
    if "--rrc-olcek" not in argv:
        raise SystemExit(f"HATA: h10 '--rrc-olcek {RRC}' ile ACIKCA cagrilmali (aksi halde K kosulur — plasebo)")
    a = R.arguman_ayristir(argv)
    if a.rrc_olcek != RRC:
        raise SystemExit(f"HATA: h10 rrc olcegi '{a.rrc_olcek}' != '{RRC}' (kart tek degeri; baska deger = baska kart)")
    return a


def main():
    argv = sys.argv[1:]
    a = rrc_denetle(argv)
    standart = R.ARTIRMALAR["standart"]

    def standart_denetimli(args, data_cfg):  # yalniz denetim: donusum nesnesi DEGISMEZ
        tf = standart(args, data_cfg)
        if SCALE_DIZGE not in str(tf):
            raise SystemExit(f"HATA (plasebo): egitim donusumunde '{SCALE_DIZGE}' yok: {tf}")
        print(f"[h10] RRC alt olcegi denetimi GECTI: {SCALE_DIZGE}")
        return tf

    R.ARTIRMALAR["standart"] = standart_denetimli
    print(f"[h10] kol: K komutu + --rrc-olcek {RRC} (RRC alt olcegi 0.08 -> 0.255)")
    try:
        rc = K.main()
    finally:
        R.ARTIRMALAR["standart"] = standart
        if a.run_dir:
            p = Path(a.run_dir) / "bellek_meta.json"
            try:
                if p.exists():
                    v = json.loads(p.read_text(encoding="utf-8"))
                    v["varyant"] = VARYANT
                    v["kaydi_yazan"] = "K sarmalayicisinin _bellek_yaz'i (varyant alani h10 sarmalayicisinca duzeltildi)"
                    R.atomik_json(p, v)
            except Exception as e:
                print(f"[h10] UYARI: bellek_meta varyant alani duzeltilemedi: {e}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
