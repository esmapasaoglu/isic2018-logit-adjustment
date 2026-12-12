#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_konum_maskeli.py — K5 ablasyonu (c): KONUM-MASKELI degerlendirme (egitimsiz; yalniz VAL). H09 tahlil-tur4 §5b oneri 3:
"konum maskelenince DF recall'u ebeveyn duzeyine donmeli" — DF mekanizmasinin model duzeyinde dogrulanmasi.

Metadata'li kosumlarin (meta_config.json olan: h09-metadata-fuzyon-384, h09-metadata-fuzyon, baseline-onbellek384-meta) ckpt/best.pt'si
val'de bes modda degerlendirilir: tam / hepsi_maskeli / yas_maskeli / cinsiyet_maskeli / konum_maskeli. Maskeleme egitimdeki
'eksik' kodlamasinin AYNISI (varyantlar/h09-metadata-fuzyon/kos.py MetaKodlayici.maskele; konum -> tum-sifir). Model kurma,
on-isleme ve tutarlilik denetimleri scripts/k5_test_degerlendir.py'den (MODUL). Eksik ckpt'ye toleransli: satir 'ckpt_yok' yazilir.
Audit kancasi: test dosyasi acilamaz (k5_test_degerlendir.test_erisim_kilidi).

Cikti (uzun bicim): sonuclar/k5-konum-maskeli.csv — kaynak, varyant, seed, mod, n, bacc, d_bacc_vs_tam, auc_makro, recall_<C>,
  auc_DF, DF->NV orani, tam-mod yeniden-uretim farki (kaynak val_bacc'ye gore), cihaz, sure.
Kullanim (WS kokunden):
  python scripts/k5_konum_maskeli.py                              # varsayilan: runs/ altindaki butun metadata'li tam kosumlar
  python scripts/k5_konum_maskeli.py --kaynak <run_id|klasor> ... --cikti sonuclar/k5-konum-maskeli-colab.csv --cihaz cuda
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
VARSAYILAN_VARYANTLAR = ("h09-metadata-fuzyon-384", "h09-metadata-fuzyon", "baseline-onbellek384-meta")


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


T = modul_yukle("k5_test_degerlendir_mod", WS / "scripts" / "k5_test_degerlendir.py")


def varsayilan_kaynaklar():
    out = []
    for v in VARSAYILAN_VARYANTLAR:
        for s in "01234":
            out += [d.name for d in T.kosum_bul(v, s)]
    return out


def degerlendir(a, kaynak_ad):
    import numpy as np
    R = T.R_()
    k = T.Kaynak(kaynak_ad)
    taban = {"kaynak_run_id": k.run_id, "varyant": k.varyant, "seed": k.seed}
    if not k.metadata:
        return [{**taban, "mod": "-", "durum": "metadata_yok"}]
    if not k.ckpt.exists():
        print(f"[k5-konum] {k.run_id}: ckpt YOK -> atlandi")
        return [{**taban, "mod": "-", "durum": "ckpt_yok"}]
    t0 = time.time()
    splits = Path(a.splits)
    bek = T.oj(splits / "isic2018_seed42.json").get("dosyalar", {})
    va = R.split_oku(splits, "val", bek)
    model, tf, cihaz, bilgi = T.model_kur(k, a.cihaz)
    amp = bool(cihaz.type == "cuda" and a.amp)
    kd = T.kodlayici_kur(k, splits)
    ob = T.onbellek_sec(k, Path(a.onbellek_256), Path(a.onbellek_384))
    satirlar, tam = [], None
    DF, NV = R.SINIFLAR.index("DF"), R.SINIFLAR.index("NV")
    for mod in T.MASKE_MODLARI:
        t1 = time.time()
        ds = T.veri_kur(k, va, tf, "onbellek", ob, Path(a.veri_kok), kd, mod)
        y, p = T.tahmin(model, ds, cihaz, amp, a.eval_batch, a.workers)
        m = R.metrikler(y, p)
        if mod == "tam":
            tam = m["bacc"]
        df = y == DF
        s = {**taban, "mod": mod, "durum": "tamam", "n": int(len(y)), "bacc": m["bacc"],
             "d_bacc_vs_tam": m["bacc"] - tam, "auc_makro": m["auc_makro"], "auc_DF": m["auc"]["DF"],
             "df_nv_orani": float((m["tahmin"][df] == NV).mean()) if df.any() else float("nan"),
             **{f"recall_{c}": m["recall"][c] for c in R.SINIFLAR},
             "kaynak_val_bacc": k.metrics.get("val_bacc"),
             "tam_yeniden_fark": (tam - k.metrics.get("val_bacc")) if mod == "tam" else "",
             "cihaz": str(cihaz) + (" amp" if amp else ""), "ckpt_epoch": bilgi["ckpt_epoch"],
             "sure_sn": round(time.time() - t1, 1)}
        satirlar.append(s)
        print(f"[k5-konum] {k.run_id} {mod:17s} bacc={m['bacc']:.4f} (d {m['bacc'] - tam:+.4f}) DF recall="
              f"{m['recall']['DF']:.3f} MEL recall={m['recall']['MEL']:.3f} auc={m['auc_makro']:.4f} ({s['sure_sn']}s)")
    print(f"[k5-konum] {k.run_id} toplam {time.time() - t0:.0f}s")
    return satirlar


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", nargs="*", default=None)
    p.add_argument("--cikti", default="sonuclar/k5-konum-maskeli.csv")
    p.add_argument("--splits", default=str(WS / "data" / "splits"))
    p.add_argument("--veri-kok", default=str(WS / "data" / "isic2018"))
    p.add_argument("--onbellek-256", default=str(WS / "data" / "onbellek_256"))
    p.add_argument("--onbellek-384", default=str(WS / "data" / "onbellek_384"))
    p.add_argument("--cihaz", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=0)
    a = p.parse_args(argv)
    T.test_erisim_kilidi()
    kaynaklar = a.kaynak if a.kaynak else varsayilan_kaynaklar()
    print(f"[k5-konum] kaynaklar ({len(kaynaklar)}): {kaynaklar}")
    tum = []
    for kk in kaynaklar:
        tum += degerlendir(a, kk)
    alanlar = []
    for s in tum:
        alanlar += [x for x in s if x not in alanlar]
    c = Path(a.cikti)
    c = c if c.is_absolute() else WS / c
    c.parent.mkdir(parents=True, exist_ok=True)
    with open(c, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        w.writerows(tum)
    print(f"[k5-konum] -> {c} ({len(tum)} satir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
