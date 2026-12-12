#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
runs_ac.py — (yerel taraf) Colab'dan indirilen runs_*.zip / ckpt_*.zip paketini yerel WS'ye
MEVCUT KAYITLARI EZMEDEN birlestirir.

Kurallar:
  * Yerelde olmayan dosya → yazilir.
  * Yerelde ayni icerikli dosya → atlanir.
  * Yerelde FARKLI icerikli dosya → yerel korunur; gelen `<ad>.colab-<zaman>` olarak yanina yazilir
    ve CATISMA olarak raporlanir (sef inceler). Istisna: runs/BILDIRIM.log satir birlesimiyle guncellenir.
  * Zip icinde mutlak yol, '..' veya beklenen kokler (runs/, kuyruk/, sonuclar/, env/) disi uye → reddedilir.
Cikis kodu: 0 sorunsuz · 1 catisma var · 2 gecersiz paket.

Kullanim (yerel, WS kokunden):
  python scripts/runs_ac.py --kok . --zip ~/Downloads/runs_xxx.zip [--zip ~/Downloads/ckpt_xxx.zip] [--kuru]
Sonra: python SK/kosum.py --kok . durum ; python SK/kuyruk.py --kok . liste
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

IZINLI_KOK = {"runs", "kuyruk", "sonuclar", "env"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".")
    p.add_argument("--zip", action="append", required=True)
    p.add_argument("--kuru", action="store_true", help="yazma; yalniz ne olacagini goster")
    a = p.parse_args()
    kok = Path(a.kok).resolve()
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    say = {"yeni": 0, "ayni": 0, "catisma": 0, "log_birlesim": 0, "red": 0}
    catismalar = []
    for zy in a.zip:
        with zipfile.ZipFile(zy) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                ad = info.filename
                pp = PurePosixPath(ad)
                if ad == "PAKET_ICERIK.json":
                    continue
                if pp.is_absolute() or ".." in pp.parts or not pp.parts or pp.parts[0] not in IZINLI_KOK \
                        or ":" in ad or "\\" in ad:
                    print(f"RED  {ad} (izinli kok disi/gecersiz yol)")
                    say["red"] += 1
                    continue
                hedef = (kok / Path(*pp.parts)).resolve()
                if kok not in hedef.parents:
                    print(f"RED  {ad} (kok disina cikiyor)")
                    say["red"] += 1
                    continue
                veri = z.read(info)
                if ad == "runs/BILDIRIM.log" and hedef.exists():
                    eski = hedef.read_text(encoding="utf-8").splitlines()
                    yeni = [s for s in veri.decode("utf-8").splitlines() if s not in set(eski)]
                    if yeni:
                        say["log_birlesim"] += len(yeni)
                        if not a.kuru:
                            birlesik = sorted(set(eski) | set(yeni))
                            hedef.write_text("\n".join(birlesik) + "\n", encoding="utf-8")
                    continue
                if hedef.exists():
                    if hedef.read_bytes() == veri:
                        say["ayni"] += 1
                        continue
                    alt = hedef.with_name(hedef.name + f".colab-{ts}")
                    catismalar.append((ad, alt))
                    say["catisma"] += 1
                    print(f"CATISMA {ad} → yerel korundu, gelen: {alt.name}")
                    if not a.kuru:
                        alt.write_bytes(veri)
                    continue
                say["yeni"] += 1
                if not a.kuru:
                    hedef.parent.mkdir(parents=True, exist_ok=True)
                    hedef.write_bytes(veri)
    print(f"[runs_ac] {'(KURU) ' if a.kuru else ''}yeni={say['yeni']} ayni={say['ayni']} "
          f"catisma={say['catisma']} log_satir={say['log_birlesim']} red={say['red']}")
    if say["red"]:
        return 2
    return 1 if catismalar else 0


if __name__ == "__main__":
    sys.exit(main())
