#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h04-randaugment/kos.py — H04 varyant kosucusu (hipotezler/H04.md).

Ebeveyn: h01-la-kayip (LA-kayip tau=1). Ebeveynden TEK fark: egitim artirma hattina (yalniz train) timm
RandAugment `rand-m9-mstd0.5-inc1` eklenir; renk titresimi (0.2) `force_color_jitter=True` ile KORUNUR
(timm, auto_augment verildiginde ColorJitter'i sessizce kapatir — transforms_factory.py:122 — bu ikinci bir
degisiklik olurdu). RRC (0.08-1.0), h/v flip 0.5, degerlendirme donusumu, kayip, optimizasyon, 224 px,
onbellek_256 ebeveynle ayni.

Uygulama notu (kart "create_transform(..., force_color_jitter=True)"): timm 1.0.31'de `create_transform`
`force_color_jitter` argumanini KABUL ETMEZ (TypeError); bu bayrak yalniz `create_transform`'un egitim dalinda
cagirdigi `timm.data.transforms_factory.transforms_imagenet_train`'de vardir. Bu yuzden ayni fabrika
fonksiyonu, `create_transform`'un ilettigi argumanlarla birebir ayni degerlerle dogrudan cagrilir
(`egitim_hatti`). Esdegerlik birim kontrolde sinanir: auto_augment=None iken `egitim_hatti` dizgesi ve
ayni tohumla urettigi tensorler `rakip_kos.artirma_standart` ile bit-bit ayni (scripts/tur2_birim_kontrol.py K1b).

Ebeveyn kaybi KOPYALANMAZ: varyantlar/h01-la-kayip/kos.py importlib ile modul olarak yuklenir (import aninda
rakip_kos.KAYIPLAR["la_tau1"] kaydini yapar; o dosyanin main()'i __main__ korumasinda oldugundan calismaz).
scripts/rakip_kos.py ve rakip/ DEGISTIRILMEZ. Yeni argparse argumani YOK.

Kosum (WS kokunden; ebeveynle ayni argumanlar + tek arguman):
    python varyantlar/h04-randaugment/kos.py <H01 argumanlari, --loss la_tau1 dahil> --aug randaug_m9
Ek cikti: {RUN_DIR}/artirma_meta.json (RandAugment yapilandirmasi + hat dizgesi).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

H01_YOL = WS / "varyantlar" / "h01-la-kayip" / "kos.py"


def ebeveyn_yukle():
    """H01 kosucusunu modul olarak yukler (la_tau1 kaydi). Ayni oturumda bir kez yuklenir."""
    ad = "h01_la_kayip_kos"
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, H01_YOL)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    if R.KAYIPLAR.get(m.KAYIP_ADI) is not m.kayip_la_tau1:
        raise SystemExit("HATA: H01 kaybi rakip_kos.KAYIPLAR'a kaydolmadi (farkli rakip_kos modulu?)")
    return m


H01 = ebeveyn_yukle()

ARTIRMA_ADI = "randaug_m9"
AA_DIZGE = "rand-m9-mstd0.5-inc1"


def egitim_hatti(args, data_cfg, auto_augment, force_color_jitter=True):
    """rakip_kos.artirma_standart ile AYNI argumanlar (create_transform'un egitim dalinin iletimi) +
    auto_augment + force_color_jitter. auto_augment=None -> ebeveyn hattinin aynisi (birim kontrol K1b)."""
    from timm.data.transforms_factory import transforms_imagenet_train
    olcek = tuple(float(x) for x in args.rrc_olcek.split(","))
    return transforms_imagenet_train(
        args.img, train_crop_mode=None, scale=olcek, ratio=(3. / 4., 4. / 3.),
        hflip=args.hflip, vflip=args.vflip, color_jitter=args.renk_titresim, color_jitter_prob=None,
        force_color_jitter=force_color_jitter, grayscale_prob=0.0, gaussian_blur_prob=0.0,
        auto_augment=auto_augment, interpolation=data_cfg["interpolation"], mean=data_cfg["mean"],
        std=data_cfg["std"], re_prob=0.0, re_mode="const", re_count=1, re_num_splits=0,
        use_prefetcher=False, normalize=True, separate=False)


def artirma_randaug_m9(args, data_cfg):
    tf = egitim_hatti(args, data_cfg, AA_DIZGE, force_color_jitter=True)
    adlar = [type(t).__name__ for t in tf.transforms]
    s = str(tf)
    # Duman kapisi (kart asama 1 "Ek denetim"): RandAugment VE ColorJitter birlikte olmali -> yoksa kosum basarisiz.
    if "RandAugment" not in adlar or "ColorJitter" not in adlar:
        raise SystemExit(f"HATA (tek-degisken ihlali): egitim hattinda RandAugment ve ColorJitter birlikte yok: {adlar}")
    if adlar.index("RandAugment") > adlar.index("ColorJitter"):
        raise SystemExit(f"HATA: beklenmeyen sira {adlar}")
    ra = tf.transforms[adlar.index("RandAugment")]
    cj = tf.transforms[adlar.index("ColorJitter")]
    meta = {"varyant": "h04-randaugment", "artirma": ARTIRMA_ADI, "auto_augment": AA_DIZGE,
            "force_color_jitter": True, "fabrika": "timm.data.transforms_factory.transforms_imagenet_train",
            "randaugment_n_islem": int(ra.num_layers), "randaugment_islemler": [o.name for o in ra.ops],
            "randaugment_buyukluk": [o.magnitude for o in ra.ops][:1], "randaugment_buyukluk_std":
                [o.magnitude_std for o in ra.ops][:1], "randaugment_p": [o.prob for o in ra.ops][:1],
            "color_jitter": str(cj), "egitim_hatti": s, "hat_sirasi": adlar}
    print(f"[h04] egitim hatti: {adlar}")
    print(f"[h04] RandAugment n={ra.num_layers} m={meta['randaugment_buyukluk']} mstd={meta['randaugment_buyukluk_std']} "
          f"p={meta['randaugment_p']} islemler={meta['randaugment_islemler']}")
    print(f"[h04] ColorJitter korundu (force_color_jitter=True): {cj}")
    if getattr(args, "run_dir", None):
        R.atomik_json(Path(args.run_dir) / "artirma_meta.json", meta)
    return tf


R.ARTIRMALAR[ARTIRMA_ADI] = artirma_randaug_m9


def _arg(ad):
    return sys.argv[sys.argv.index(ad) + 1] if ad in sys.argv and sys.argv.index(ad) + 1 < len(sys.argv) else None


def main():
    if _arg("--aug") != ARTIRMA_ADI:
        raise SystemExit(f"HATA: h04 kosucusu '--aug {ARTIRMA_ADI}' ile cagrilmali (aksi halde ebeveyn kosulur — plasebo)")
    if _arg("--loss") != H01.KAYIP_ADI:
        raise SystemExit(f"HATA: h04'un ebeveyni H01: '--loss {H01.KAYIP_ADI}' zorunlu (aksi halde iki degisken degisir)")
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
