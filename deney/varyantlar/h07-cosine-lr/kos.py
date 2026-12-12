#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h07-cosine-lr/kos.py — H07 varyant kosucusu (hipotezler/H07.md).

Ebeveyn: h05-cozunurluk-384 (384 px + onbellek_384, LA-kayip tau=1). Ebeveynden TEK fark: ogrenme orani
cizelgesi sabit -> cosine (`--zamanlayici cosine`; rakip_kos.py'nin MEVCUT kancasi: timm
CosineLRScheduler(t_initial=--epoch, warmup_t=0, lr_min=0.01*lr), her epoch sonunda step(ep)). Baslangic lr 1e-4,
Adam, wd 0, artirma, b32, 20 ep, secim kurali, seed'ler ebeveynle ayni.

Uygulama (kart "Uygulama notu"):
  (1) varyantlar/h05-cozunurluk-384/kos.py importlib ile MODUL olarak yuklenir (o da H01 la_tau1 kaydini,
      onbellek-384 denetimini ve bellek_meta yazimini getirir) — kopya yok;
  (2) on-denetim: argv'de `--zamanlayici cosine` VAR ve `--isinma-epoch` verilmemis/0 (aksi halde ebeveyn
      kosulur ya da ikinci degisken girer -> SystemExit);
  (3) H05 modulunun main()'i cagrilir (H05'in --img 384 / --loss la_tau1 / aug=standart / sampler=yok /
      onbellek-384 denetimleri AYNEN gecerli);
  (4) plasebo denetimi (kart yan-etki (1)): kosum bitince gecmis.csv lr sutunu (epoch basindaki lr) cosine
      formuluyle karsilastirilir (lr_e = lr_min + 0.5 (lr0 - lr_min)(1 + cos(pi (e-1)/T)), T = --epoch);
      uymazsa {RUN_DIR}/lr_denetim.json 'uyumsuz' yazilir ve kosum rc!=0 ile biter (koşum gecersiz);
  (5) bellek_meta.json `varyant` alani `h07-cosine-lr` olarak duzeltilir (H05 fonksiyonu sabit ad yazar).
scripts/rakip_kos.py, scripts/onbellek_olustur.py ve rakip/ DEGISTIRILMEZ. Yeni argparse argumani YOK.

Kosum (WS kokunden; ebeveynle ayni argumanlar + tek arguman):
    python varyantlar/h07-cosine-lr/kos.py <H05 argumanlari aynen> --zamanlayici cosine
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

H05_YOL = WS / "varyantlar" / "h05-cozunurluk-384" / "kos.py"
VARYANT = "h07-cosine-lr"
ZAMANLAYICI = "cosine"
LR_MIN_ORAN = 0.01   # rakip_kos.py: lr_min = a.lr * 0.01 (kancanin varsayilani; kart: lr_min 1e-6)
GORELI_TOL = 0.005   # gecmis.csv lr '%.3e' ile yazilir (4 anlamli basamak) -> 5e-4 yuvarlama + pay


def ebeveyn_yukle():
    """H05 kosucusunu modul olarak yukler (H01 la_tau1 kaydi + onbellek_denetle + _bellek_yaz). Bir kez."""
    ad = "h05_cozunurluk_384_kos"
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, H05_YOL)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    if R.KAYIPLAR.get(m.H01.KAYIP_ADI) is not m.H01.kayip_la_tau1:
        raise SystemExit("HATA: H01 kaybi rakip_kos.KAYIPLAR'a kaydolmadi (farkli rakip_kos modulu?)")
    return m


H05 = ebeveyn_yukle()


def beklenen_lr(T: int, lr0: float, lr_min_oran: float = LR_MIN_ORAN):
    """Epoch basindaki lr dizisi (e = 1..T): rakip_kos dongusu lr'yi step(ep) ONCESI okur."""
    lr_min = lr0 * lr_min_oran
    return [lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * (e - 1) / T)) for e in range(1, T + 1)]


def lr_denetle(gecmis_yol: Path, T: int, lr0: float):
    """gecmis.csv lr sutunu cosine formuluyle uyusuyor mu? -> (ok, ayrinti)."""
    with open(gecmis_yol, encoding="utf-8", newline="") as f:
        olc = [float(r["lr"]) for r in csv.DictReader(f)]
    bek = beklenen_lr(T, lr0)
    if len(olc) != T:
        return False, {"olculen": olc, "beklenen": bek, "neden": f"{len(olc)} epoch satiri != T={T}"}
    sapma = [abs(o - b) / b for o, b in zip(olc, bek)]
    ok = max(sapma) <= GORELI_TOL and (T < 2 or olc[1] < olc[0])
    return ok, {"olculen": olc, "beklenen": [float(f"{b:.4e}") for b in bek], "max_goreli_sapma": max(sapma),
                "tolerans": GORELI_TOL}


def _arg(argv, ad):
    return argv[argv.index(ad) + 1] if ad in argv and argv.index(ad) + 1 < len(argv) else None


def _bellek_varyant_duzelt(rd):
    if not rd:
        return
    p = Path(rd) / "bellek_meta.json"
    try:
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))
            v["varyant"] = VARYANT
            v["kaydi_yazan"] = "h05-cozunurluk-384/kos.py:_bellek_yaz (varyant alani h07 sarmalayicisinca duzeltildi)"
            R.atomik_json(p, v)
    except Exception as e:  # bellek kaydi kosumu bozmaz
        print(f"[h07] UYARI: bellek_meta varyant alani duzeltilemedi: {e}")


def main():
    argv = sys.argv[1:]
    if _arg(argv, "--zamanlayici") != ZAMANLAYICI:
        raise SystemExit(f"HATA: h07 kosucusu '--zamanlayici {ZAMANLAYICI}' ile cagrilmali (aksi halde ebeveyn H05 "
                         f"kosulur — plasebo)")
    if _arg(argv, "--isinma-epoch") not in (None, "0"):
        raise SystemExit("HATA: h07 isinmasiz cosine'dir (kart: warmup_t=0); '--isinma-epoch' verilemez "
                         "(ikinci degisken — ablasyon (b) ayri kosum)")
    a = R.arguman_ayristir(argv)  # yalniz denetim icin (H05.main / R.main ayni argv'yi yeniden ayristirir)
    print(f"[h07] cizelge: CosineLRScheduler(t_initial={a.epoch}, warmup_t={a.isinma_epoch}, lr0={a.lr:.3e}, "
          f"lr_min={a.lr * LR_MIN_ORAN:.3e}); beklenen epoch-basi lr: "
          f"{[float(f'{x:.3e}') for x in beklenen_lr(a.epoch, a.lr)]}")
    try:
        rc = H05.main()  # H05 denetimleri + R.main(argv) + finally bellek_meta
    finally:
        _bellek_varyant_duzelt(a.run_dir)
    if rc not in (0, None):
        return rc
    ok, ayr = lr_denetle(Path(a.run_dir) / "gecmis.csv", a.epoch, a.lr)
    ayr.update({"varyant": VARYANT, "durum": "uyumlu" if ok else "uyumsuz"})
    R.atomik_json(Path(a.run_dir) / "lr_denetim.json", ayr)
    print(f"[h07] lr plasebo denetimi: {'UYUMLU' if ok else 'UYUMSUZ'} max goreli sapma "
          f"{ayr.get('max_goreli_sapma', float('nan')):.2e}; olculen={ayr['olculen']}")
    if not ok:
        raise SystemExit("HATA (plasebo): gecmis.csv lr sutunu cosine cizelgesine uymuyor — cizelge devreye "
                         "girmemis; kosum GECERSIZ (kart yan-etki (1))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
