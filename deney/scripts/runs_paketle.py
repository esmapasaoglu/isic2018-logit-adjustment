#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
runs_paketle.py — (Colab tarafi) kuyruk bittikten/durduktan sonra kosum kayitlarini tek zip'e koyar;
zip files.download ile yerele indirilir ve yerelde scripts/runs_ac.py ile WS'ye birlestirilir.
Colab oturumu kapaninca /content silinir — bu zip runs/ kaliciliginin TEK yoludur (Drive yok).

Icerik (WS-goreli yollar): runs/** (ckpt/*.pt, *.tmp, .pid HARIC), kuyruk/**, sonuclar/**,
env/ortam-colab.*, env/requirements-colab.lock. Kok: zip icinde dogrudan runs/, kuyruk/ ...
--ckpt: AYRICA runs/*/ckpt/*.pt dosyalarini ayri bir zip'e koyar (K5 kilitli degerlendirmesi icin
gerekli; ~16 MB/kosum). Kosum agirliklari kaybolursa K5'te yeniden egitim gerekir.

Kullanim (Colab, WS kokunden):
  python scripts/runs_paketle.py --kok . --cikti /content/isic34/paket_out [--ckpt] [--sadece-kuyruk k3-baseline]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import zipfile
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HARIC_SON_EK = (".tmp", ".pt", ".pth", ".ckpt", ".pyc")
HARIC_AD = {".pid"}


def run_kuyrugu(d: Path):
    try:
        return json.loads((d / "config.json").read_text(encoding="utf-8")).get("kuyruk")
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".")
    p.add_argument("--cikti", required=True, help="zip'lerin yazilacagi klasor")
    p.add_argument("--ckpt", action="store_true", help="agirliklari ayri zip'e de koy")
    p.add_argument("--sadece-kuyruk", default=None, help="yalniz bu kuyruga ait run klasorleri")
    a = p.parse_args()
    kok = Path(a.kok).resolve()
    out = Path(a.cikti)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    ana = out / f"runs_{platform.node() or 'colab'}_{ts}.zip"

    dosyalar, ckptler = [], []
    runs = kok / "runs"
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        if d.is_dir() and d.name != "kuyruklar":
            if a.sadece_kuyruk and run_kuyrugu(d) != a.sadece_kuyruk:
                continue
            for f in d.rglob("*"):
                if not f.is_file():
                    continue
                if f.suffix in (".pt", ".pth", ".ckpt"):
                    ckptler.append(f)
                elif f.suffix not in HARIC_SON_EK and f.name not in HARIC_AD:
                    dosyalar.append(f)
    for f in [runs / "BILDIRIM.log", runs / "README.md"]:
        if f.exists():
            dosyalar.append(f)
    for alt in ["runs/kuyruklar", "kuyruk", "sonuclar"]:
        dd = kok / alt
        if dd.exists():
            dosyalar += [f for f in dd.rglob("*") if f.is_file() and f.suffix not in HARIC_SON_EK]
    for ad in ["ortam-colab.md", "ortam-colab.json", "ortam-colab-rapor.md", "ortam-colab-rapor.json", "requirements-colab.lock"]:
        f = kok / "env" / ad
        if f.exists():
            dosyalar.append(f)

    icerik = []
    with zipfile.ZipFile(ana, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(set(dosyalar)):
            rel = f.relative_to(kok).as_posix()
            z.write(f, rel)
            icerik.append({"yol": rel, "bayt": f.stat().st_size,
                           "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
        z.writestr("PAKET_ICERIK.json", json.dumps({"olusturma": ts, "makine": platform.node(),
                                                     "kok": str(kok), "dosyalar": icerik}, indent=1))
    print(f"[runs_paketle] {ana} ({ana.stat().st_size / 2**20:.2f} MiB, {len(icerik)} dosya)")
    if a.ckpt and ckptler:
        cz = out / f"ckpt_{platform.node() or 'colab'}_{ts}.zip"
        with zipfile.ZipFile(cz, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(ckptler):
                z.write(f, f.relative_to(kok).as_posix())
        print(f"[runs_paketle] {cz} ({cz.stat().st_size / 2**20:.1f} MiB, {len(ckptler)} agirlik)")
    elif ckptler:
        print(f"[runs_paketle] NOT: {len(ckptler)} agirlik dosyasi pakete alinmadi (--ckpt ile ayri zip).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
