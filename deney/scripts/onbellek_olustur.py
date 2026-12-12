#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
onbellek_olustur.py — Goruntu ONBELLEGI: train/val/resmi_val goruntulerini BIR KEZ cozup kisa kenari
--kisa-kenar piksele (varsayilan 256) yeniden boyutlar ve tek bir uint8 numpy memmap'e yazar.
Neden: Colab T4 calisma zamaninda yalniz 2 CPU cekirdegi var; her epoch 600x450 JPEG cozumu
veri yukleyiciyi darbogaz yapar. Onbellekten okuma JPEG cozumunu ortadan kaldirir.

Baseline ve TUM varyantlar AYNI onbellegi kullanir (rakip_kos.py --onbellek <klasor>); onbellek
parametreleri (kisa kenar, interpolasyon) her kosumun rakip_config.json ve metrics.json'ina
(onbellek_kisa_kenar) yazilir — farkli onbellekle kosulmus kollar karsilastirilmaz.
Protokol etkisi: rakip/KURULUM.md "Protokol farklari" tablosu (RRC kucuk olcekte daha az ayrinti).

Kilit: yalniz train.csv, val.csv, resmi_val.csv okunur. Kilitli bolum (K5) icin onbellek K5'te
ayrica, ayri bir klasore uretilir; bu betik o bolumu reddeder.

Cikti (<cikti>/):
  goruntuler_u8.npy   (N, H, W, 3) uint8, np.lib.format memmap
  indeks.csv          image_id, satir, bolum, yol
  onbellek.json       meta: kisa_kenar, boyut, interpolasyon, kaynak split sha256, olusturma

Kullanim (WS kokunden):
  python scripts/onbellek_olustur.py --veri-kok /content/isic34/data/isic2018 --splits data/splits \
      --cikti /content/isic34/data/onbellek_256 --kisa-kenar 256 --isci 2
Idempotent: onbellek.json ayni parametre + ayni split hash'leriyle varsa ve tamamsa atlanir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

BOLUMLER = ["train", "val", "resmi_val"]
SURUM = 1


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hedef_boyut(w: int, h: int, kisa: int):
    if w <= h:
        return kisa, int(round(h * kisa / w))
    return int(round(w * kisa / h)), kisa


def _isle(arg):
    yol, W, H = arg
    from PIL import Image
    import numpy as np
    with Image.open(yol) as im:
        im = im.convert("RGB")
        if im.size != (W, H):
            im = im.resize((W, H), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri-kok", default="data/isic2018")
    p.add_argument("--splits", default="data/splits")
    p.add_argument("--cikti", required=True)
    p.add_argument("--kisa-kenar", type=int, default=256)
    p.add_argument("--isci", type=int, default=max(1, (os.cpu_count() or 1)))
    p.add_argument("--zorla", action="store_true")
    a = p.parse_args()

    veri_kok, splits, cikti = Path(a.veri_kok), Path(a.splits), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    bek = json.loads((splits / "isic2018_seed42.json").read_text(encoding="utf-8"))["dosyalar"]
    satirlar, hashler = [], {}
    for b in BOLUMLER:
        assert "test" not in b
        yol = splits / f"{b}.csv"
        h = sha256(yol)
        if h != bek.get(f"{b}.csv"):
            raise SystemExit(f"HATA: {yol} sha256 uyusmuyor ({h})")
        hashler[f"{b}.csv"] = h
        with open(yol, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                satirlar.append((r["image_id"], b, r["yol"]))
    # ayni goruntu birden cok bolumde olmamali (sizinti denetimi K2'de 0) — yine de tekillestir
    gorulen, tekil = set(), []
    for s in satirlar:
        if s[0] not in gorulen:
            gorulen.add(s[0]); tekil.append(s)
    if len(tekil) != len(satirlar):
        raise SystemExit(f"HATA: bolumler arasi tekrar eden image_id: {len(satirlar) - len(tekil)}")

    from PIL import Image
    with Image.open(veri_kok / tekil[0][2]) as im0:
        W0, H0 = im0.size
    W, H = hedef_boyut(W0, H0, a.kisa_kenar)
    meta = {"surum": SURUM, "kisa_kenar": a.kisa_kenar, "boyut_wh": [W, H], "kaynak_boyut_wh": [W0, H0],
            "interpolasyon": "PIL.BICUBIC (antialias)", "n": len(tekil), "bolumler": BOLUMLER,
            "split_sha256": hashler}
    mj = cikti / "onbellek.json"
    if mj.exists() and not a.zorla:
        eski = json.loads(mj.read_text(encoding="utf-8"))
        if all(eski.get(k) == meta[k] for k in ("surum", "kisa_kenar", "boyut_wh", "n", "split_sha256")) \
                and eski.get("tamam"):
            print(f"[onbellek] mevcut ve tamam, atlandi: {cikti} ({eski['n']} goruntu, {W}x{H})")
            return 0

    import numpy as np
    # tum kaynaklar ayni boyutta olmali (K2: 600x450 hepsi) — degilse yine W,H'ye yeniden boyutlanir ama uyar
    t0 = time.time()
    arr = np.lib.format.open_memmap(cikti / "goruntuler_u8.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(tekil), H, W, 3))
    isler = [(str(veri_kok / s[2]), W, H) for s in tekil]
    print(f"[onbellek] {len(tekil)} goruntu → {W}x{H} uint8, isci={a.isci}, cikti={cikti}")
    with ProcessPoolExecutor(max_workers=a.isci) as ex:
        for i, x in enumerate(ex.map(_isle, isler, chunksize=32)):
            arr[i] = x
            if (i + 1) % 1000 == 0:
                print(f"[onbellek] {i + 1}/{len(tekil)} ({time.time() - t0:.0f}s)")
    arr.flush()
    del arr
    with open(cikti / "indeks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "satir", "bolum", "yol"])
        for i, s in enumerate(tekil):
            w.writerow([s[0], i, s[1], s[2]])
    meta.update({"tamam": True, "olusturma": datetime.now().isoformat(timespec="seconds"),
                 "sure_sn": round(time.time() - t0, 1),
                 "boyut_bayt": (cikti / "goruntuler_u8.npy").stat().st_size})
    mj.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[onbellek] TAMAM {len(tekil)} goruntu, {meta['boyut_bayt'] / 2**30:.2f} GiB, {meta['sure_sn']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
