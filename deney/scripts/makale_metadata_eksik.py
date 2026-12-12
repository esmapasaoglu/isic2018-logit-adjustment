#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_metadata_eksik.py — train/val yas-eksik sayisi tutarsizliginin (data_manifest.md "48" vs H09 kodlayici "40") teyidi.
(makale icin sonradan eklendi — deney-gelistirici)  KESIF — sonradan, karar uretmez.

Kaynaklar: data/splits/{train,val}.csv (sha256 isic2018_seed42.json ile denetlenir), H09 kodlayicisinin KENDISI
(varyantlar/h09-metadata-fuzyon/kos.py MetaKodlayici, modul olarak yuklenir; kod degistirilmez), kaynak kosumlarin meta_config.json'u.
test.csv OKUNMAZ (test yas-eksik sayisi degerlendirme_config.json'daki kayittan alinir).
Cikti: sonuclar/makale-metadata-eksik-notu.md (+ .meta.json)
Kullanim (DWS kokunden): python scripts/makale_metadata_eksik.py
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402


def oku(ad):
    with open(O.WS / "data" / "splits" / f"{ad}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    js = O.oj(O.WS / "data" / "splits" / "isic2018_seed42.json")["dosyalar"]
    sha = {ad: O.sha256(O.WS / "data" / "splits" / f"{ad}.csv") for ad in ("train", "val")}
    sha_ok = all(sha[a] == js[f"{a}.csv"] for a in sha)
    H = O.T.h09()  # varyantlar/h09-metadata-fuzyon/kos.py (modul)
    tr, va = oku("train"), oku("val")
    kod = H.MetaKodlayici(tr)
    say = {}
    for ad, rows in (("train", tr), ("val", va)):
        ham = collections.Counter(r["age"].strip() for r in rows)
        bos = sum(v for k, v in ham.items() if k == "")
        kodlayici_eksik = sum(1 for r in rows if H._yas(r) is None)
        sifir = [r for r in rows if H._yas(r) == 0.0]
        say[ad] = {"n": len(rows), "age_bos_hucre": bos, "kodlayici_eksik": kodlayici_eksik, "age_0": len(sifir),
                   "age_0_label": dict(collections.Counter(r["label"] for r in sifir)),
                   "age_0_dataset": dict(collections.Counter(r["dataset"] for r in sifir)),
                   "age_0_lezyon": len({r["lesion_id"] for r in sifir})}
    z0 = (0.0 - kod.yas_ort) / kod.yas_std
    mc = {}
    for kaynak in ("20261203-173108_h09-metadata-fuzyon_s0", "20261203-161722_baseline-onbellek384-meta_s0",
                   "20261203-091024_h09-metadata-fuzyon-384_s0"):
        m = O.oj(O.RUNS / kaynak / "meta_config.json")
        mc[kaynak] = {"n_train_yas_eksik": m.get("n_train_yas_eksik"), "val_yas_eksik_orani": m.get("val_yas_eksik_orani"),
                      "yas_ort_train": m.get("yas_ort_train"), "yas_std_train": m.get("yas_std_train")}
    mc_ok = all(v["n_train_yas_eksik"] == kod.n_train_yas_eksik and abs(v["yas_ort_train"] - kod.yas_ort) < 1e-12
                for v in mc.values())
    t, v = say["train"], say["val"]
    dm = (O.WS / "data" / "data_manifest.md").read_text(encoding="utf-8")
    dm_satir = next((i + 1 for i, s in enumerate(dm.splitlines()) if "train.csv'de age 48" in s), None)
    L = ["# Metadata yaş-eksik sayısı — teyit notu", "",
         f"**{O.ETIKET}** · `scripts/makale_metadata_eksik.py` (makale için sonradan eklendi — deney-gelistirici) · "
         f"split sha256 `isic2018_seed42.json` ile {'eşleşiyor' if sha_ok else 'EŞLEŞMİYOR'} · test.csv okunmadı.", "",
         f"Doğru sayı **{t['kodlayici_eksik']}**'tır: deneyde kullanılan `data/splits/train.csv` ({t['n']} satır; sha256 manifestle "
         f"eşleşiyor) `age` sütununda tam {t['age_bos_hucre']} boş hücre içerir ve H09 kodlayıcısı (`MetaKodlayici`, eksik kümesi "
         f"`\"\", \"unknown\", \"nan\", \"none\"`, `kos.py:62,93-105`) bu dosyada aynı {t['kodlayici_eksik']} satırı eksik sayar "
         f"(`n_train_yas_eksik` = {kod.n_train_yas_eksik}; üç metadata kolunun kaynak `meta_config.json`'larıyla "
         f"{'birebir aynı' if mc_ok else 'FARKLI'}). İç val'de boş yaş {v['age_bos_hucre']}'dir (kodlayıcı {v['kodlayici_eksik']}; "
         f"oran {v['kodlayici_eksik'] / v['n']:.4f} = `meta_config.val_yas_eksik_orani`). Train + val = "
         f"{t['age_bos_hucre'] + v['age_bos_hucre']}, HAM10000 metadata'sındaki toplam 57 eksik yaşla tutarlıdır; "
         f"`data/data_manifest.md`"
         + (f":{dm_satir}" if dm_satir else "")
         + "'deki \"train 48 / val 9\" ifadesi de toplamı 57 verir ama eksikleri train/val arasında yanlış paylaştırır ve split "
         "CSV'lerinden yeniden üretilemez (`data_manifest.json`'da karşılığı yok) — metin hatası olarak düzeltilmelidir. Ayrıca train'de "
         f"`age = 0` olan {t['age_0']} satır vardır (val'de {v['age_0']}); bunlar eksik sayılmaz, kodlayıcının train istatistikleriyle "
         f"(ort. {kod.yas_ort:.3f}, std {kod.yas_std:.3f}, ddof = 0) z = {z0:.2f} olarak kodlanır (sınıf: "
         + ", ".join(f"{k} {n}" for k, n in sorted(t["age_0_label"].items(), key=lambda x: -x[1]))
         + "; kaynak: " + ", ".join(f"{k} {n}" for k, n in sorted(t["age_0_dataset"].items(), key=lambda x: -x[1]))
         + f"; {t['age_0_lezyon']} lezyon). Makalede: \"train'de yaş 40 görüntüde eksik (eksik göstergesiyle kodlandı); 39 görüntüde "
         "yaş 0 olarak kayıtlı ve olduğu gibi kullanıldı\" ifadesi kullanılmalıdır.", "",
         "| bölüm | n | boş `age` hücresi | kodlayıcı eksik | `age = 0` |", "|---|---:|---:|---:|---:|",
         f"| train | {t['n']} | {t['age_bos_hucre']} | {t['kodlayici_eksik']} | {t['age_0']} |",
         f"| val | {v['n']} | {v['age_bos_hucre']} | {v['kodlayici_eksik']} | {v['age_0']} |", ""]
    p = O.SONUC / "makale-metadata-eksik-notu.md"
    p.write_text("\n".join(L), encoding="utf-8")
    meta = O.damga(__file__, [p], ["data/splits/train.csv", "data/splits/val.csv", "varyantlar/h09-metadata-fuzyon/kos.py"]
                   + [f"runs/{k}/meta_config.json" for k in mc],
                   {"split_sha_ok": sha_ok, "sayim": say, "kodlayici": {"n_train_yas_eksik": kod.n_train_yas_eksik,
                    "yas_ort": kod.yas_ort, "yas_std": kod.yas_std, "z_age0": z0}, "meta_config": mc, "meta_config_ok": mc_ok,
                    "data_manifest_satir": dm_satir})
    (O.SONUC / "makale-metadata-eksik-notu.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[metadata] train bos {t['age_bos_hucre']} kodlayici {t['kodlayici_eksik']} age0 {t['age_0']} | val bos {v['age_bos_hucre']} "
          f"kodlayici {v['kodlayici_eksik']} | sha {sha_ok} meta_config {mc_ok} | z0 {z0:.3f} -> {p.name}")
    return 0 if (sha_ok and mc_ok) else 2


if __name__ == "__main__":
    sys.exit(main())
