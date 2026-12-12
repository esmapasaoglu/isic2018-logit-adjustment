#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
colab_paket.py — (yerel taraf) WS'nin Colab'a tasinacak KUCUK aynasini zip'ler (veri HARIC).
Zip koku `isic34/` → Colab'da `/content` altina acilinca `/content/isic34/WS` ve `/content/isic34/SK` olusur
(`/content/isic34/data` veri_indir.py ile ayrica dolar; zip ona dokunmaz).

Icerik:
  isic34/WS/scripts/*.py, data/splits/{train,val,resmi_val}.csv + isic2018_seed42.json + TEST_KILITLI.txt,
  data/data_manifest.{md,json}, kuyruk/*, notlar/*, konu.{md,json}, env/{KURULUM.md,requirements.lock,ortam-colab.md},
  rakip/{KURULUM.md,YAMALAR.md}, colab/*.ipynb, runs/README.md,
  (K4) hipotezler/*.md, varyantlar/** (kos.py, README, agirliklar.json, birim kontrol log'u; __pycache__ haric)
  isic34/SK/{kosum,kuyruk,beklenti_kontrol,ortam_raporu,replikasyon_kapisi,leaderboard}.py
HARIC (bilincli): data/splits/test.csv (KILITLI — K5'te ayrica tasinir), data/isic2018, data/raw, data/onbellek*,
  data/denetim (goruntu_listesi.csv kilitli bolum istatistigi icerir), runs/<kosumlar>, rakip/pytorch-image-models
  (Colab'da pip timm==1.0.31), dashboard_guncelle.py (Colab'da proje koku yok).
Boyut siniri 10 MB; asilirsa hata.

Kullanim (WS kokunden):
  python scripts/colab_paket.py --kok . --sk ../tools --cikti colab/isic34_ws_paket.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SK_DOSYALAR = ["kosum.py", "kuyruk.py", "beklenti_kontrol.py", "ortam_raporu.py", "replikasyon_kapisi.py",
               "leaderboard.py"]
WS_DOSYALAR = ["konu.md", "konu.json", "data/data_manifest.md", "data/data_manifest.json",
               "data/splits/train.csv", "data/splits/val.csv", "data/splits/resmi_val.csv",
               "data/splits/isic2018_seed42.json", "data/splits/TEST_KILITLI.txt",
               "env/KURULUM.md", "env/requirements.lock", "env/ortam-colab.md",
               "rakip/KURULUM.md", "rakip/YAMALAR.md", "runs/README.md"]
WS_KLASORLER = [("scripts", "*.py"), ("kuyruk", "*"), ("notlar", "*"), ("colab", "*.ipynb"), ("hipotezler", "*.md"),
                ("varyantlar", "**/*")]
HARIC_PARCA = ("__pycache__",)  # varyantlar/** icinde
HARIC_SONEK = (".pyc", ".tmp")
SINIR = 10 * 2 ** 20


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".")
    p.add_argument("--sk", required=True)
    p.add_argument("--cikti", default="colab/isic34_ws_paket.zip")
    a = p.parse_args()
    kok, sk = Path(a.kok).resolve(), Path(a.sk).resolve()
    cikti = Path(a.cikti)
    if not cikti.is_absolute():
        cikti = kok / cikti
    cikti.parent.mkdir(parents=True, exist_ok=True)

    secim = []  # (kaynak, zip icindeki yol)
    for r in WS_DOSYALAR:
        f = kok / r
        if f.exists():
            secim.append((f, f"isic34/WS/{r}"))
        else:
            print(f"UYARI: yok, atlandi: {r}")
    for d, desen in WS_KLASORLER:
        for f in sorted((kok / d).glob(desen)) if (kok / d).exists() else []:
            if any(x in f.parts for x in HARIC_PARCA) or f.suffix in HARIC_SONEK:
                continue
            if f.is_file() and f.resolve() != cikti.resolve():
                secim.append((f, f"isic34/WS/{f.relative_to(kok).as_posix()}"))
    for ad in SK_DOSYALAR:
        secim.append((sk / ad, f"isic34/SK/{ad}"))

    # kilit denetimi (+ runs/ kosum klasorleri pakete GIRMEZ: Colab'daki mevcut runs ezilmesin)
    for f, z in secim:
        if z.startswith("isic34/WS/runs/") and z != "isic34/WS/runs/README.md":
            raise SystemExit(f"HATA: runs/ kosum dosyasi pakete giriyor: {z}")
        if f.name == "test.csv" or "goruntu_listesi" in f.name or f.suffix in (".pt", ".pth", ".jpg", ".npy"):
            raise SystemExit(f"HATA: kilitli/yasak dosya pakete giriyor: {z}")

    icerik = []
    tmp = cikti.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f, z in secim:
            b = f.read_bytes()
            zf.writestr(z, b)
            icerik.append({"yol": z, "bayt": len(b), "sha256": hashlib.sha256(b).hexdigest()})
        zf.writestr("isic34/WS/PAKET_ICERIK.json",
                    json.dumps({"olusturma": datetime.now().isoformat(timespec="seconds"),
                                "dosyalar": icerik}, ensure_ascii=False, indent=1))
    boyut = tmp.stat().st_size
    if boyut > SINIR:
        tmp.unlink()
        raise SystemExit(f"HATA: paket {boyut / 2**20:.2f} MiB > 10 MiB")
    tmp.replace(cikti)
    print(f"[colab_paket] {cikti} — {len(icerik)} dosya, {boyut / 2**20:.2f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
