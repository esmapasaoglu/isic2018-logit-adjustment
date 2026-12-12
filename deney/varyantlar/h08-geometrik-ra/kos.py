#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h08-geometrik-ra/kos.py — H08 varyant kosucusu (hipotezler/H08.md).

Ebeveyn: h05-cozunurluk-384 (384 px + onbellek_384, LA-kayip tau=1). Ebeveynden TEK fark: egitim artirma hattina
(yalniz train) YALNIZ-GEOMETRIK RandAugment eklenir:
    timm rand_augment_transform("rand-m9-mstd0.5-inc1", aa_params, transforms=GEO)
    GEO = [Rotate, ShearX, ShearY, TranslateXRel, TranslateYRel]   (n=2 islem/goruntu, m=9, mstd=0.5, p=0.5)
aa_params timm'in kendi formuluyle (transforms_imagenet_train ile ayni): translate_const=int(min(img)*0.45),
img_mean=tuple(min(255, round(255*m)) for m in mean), interpolation=str_to_pil_interp(data_cfg interpolation).
Konum timm'in RandAugment'i koydugu yer: RRC + h/v flip'ten SONRA, ColorJitter'dan ONCE (primary -> secondary[RA, CJ]
-> final; force_color_jitter=True davranisiyla esdeger). ColorJitter 0.2 korunur. Fotometrik islem YOK.

Uygulama (kart "Uygulama notu"):
  * varyantlar/h05-cozunurluk-384/kos.py MODUL olarak yuklenir (H01 la_tau1 kaydi, onbellek_denetle, _bellek_yaz;
    kopya yok). H05'in main()'i `aug == "standart"` sarti koydugu icin CAGRILMAZ; bu sarmalayici ayni denetimleri
    kendisi yapar (--img 384, --loss la_tau1, sampler=yok, onbellek-384) + `--aug geo_randaug_m9` zorunlu +
    `--zamanlayici sabit` (ikinci degisken girmesin).
  * R.ARTIRMALAR["geo_randaug_m9"] = artirma_geo_randaug_m9 (import aninda; argparse choices icin) ve R.main()
    `_bellek_yaz` finally sarmaliyla cagrilir (bellek_meta.json `varyant` = h08-geometrik-ra).
  * ebeveyn_hatti(): transforms_imagenet_train(auto_augment=None) — rakip_kos.artirma_standart'in (create_transform
    egitim dali) ilettigi degerlerle birebir; birim kontrol: dizge + ayni tohumla tensorler bit-bit esit.
  * Duman kapisi (kart asama 1 "Ek denetim"): RandAugment islem adlari TAM OLARAK GEO degilse, ColorJitter yoksa ya da
    sira RRC/flip -> RA -> CJ degilse SystemExit.
scripts/rakip_kos.py, scripts/onbellek_olustur.py ve rakip/ DEGISTIRILMEZ. Yeni argparse argumani YOK.

Kosum (WS kokunden; ebeveynle ayni argumanlar + tek arguman):
    python varyantlar/h08-geometrik-ra/kos.py <H05 argumanlari aynen> --aug geo_randaug_m9
Ek cikti: {RUN_DIR}/artirma_meta.json (RA yapilandirmasi + hat dizgesi), bellek_meta.json, kayip_meta.json (H01).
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
VARYANT = "h08-geometrik-ra"
ARTIRMA_ADI = "geo_randaug_m9"
AA_DIZGE = "rand-m9-mstd0.5-inc1"
GEO = ["Rotate", "ShearX", "ShearY", "TranslateXRel", "TranslateYRel"]
FOTOMETRIK = ["AutoContrast", "Equalize", "Invert", "Posterize", "Solarize", "SolarizeAdd", "Color", "Contrast",
              "Brightness", "Sharpness"]  # 'Increasing' surumleri dahil (ad onekiyle denetlenir)


def ebeveyn_yukle():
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


def ebeveyn_hatti(args, data_cfg):
    """rakip_kos.artirma_standart ile AYNI hat (create_transform'un egitim dalinin transforms_imagenet_train'e
    ilettigi degerler; auto_augment=None). Birim kontrol: dizge + tensor bit-bit esit."""
    from timm.data.transforms_factory import transforms_imagenet_train
    olcek = tuple(float(x) for x in args.rrc_olcek.split(","))
    return transforms_imagenet_train(
        args.img, train_crop_mode=None, scale=olcek, ratio=(3. / 4., 4. / 3.),
        hflip=args.hflip, vflip=args.vflip, color_jitter=args.renk_titresim, color_jitter_prob=None,
        force_color_jitter=False, grayscale_prob=0.0, gaussian_blur_prob=0.0,
        auto_augment=None, interpolation=data_cfg["interpolation"], mean=data_cfg["mean"],
        std=data_cfg["std"], re_prob=0.0, re_mode="const", re_count=1, re_num_splits=0,
        use_prefetcher=False, normalize=True, separate=False)


def aa_params_timm(img, data_cfg):
    """timm transforms_imagenet_train'in RandAugment icin kurdugu aa_params (timm 1.0.31 ile ayni formul)."""
    from timm.data.transforms import str_to_pil_interp
    img_min = min(img) if isinstance(img, (tuple, list)) else img
    p = dict(translate_const=int(img_min * 0.45),
             img_mean=tuple([min(255, round(255 * x)) for x in data_cfg["mean"]]))
    interp = data_cfg.get("interpolation")
    if interp and interp != "random":
        p["interpolation"] = str_to_pil_interp(interp)
    return p


def geo_randaugment(args, data_cfg):
    from timm.data.auto_augment import rand_augment_transform
    return rand_augment_transform(AA_DIZGE, aa_params_timm(args.img, data_cfg), transforms=list(GEO))


def hat_denetle(tf):
    """Duman kapisi: [RRC, (HFlip), (VFlip), RandAugment(GEO), ColorJitter, ToTensor, Normalize]."""
    adlar = [type(t).__name__ for t in tf.transforms]
    if adlar.count("RandAugment") != 1 or "ColorJitter" not in adlar:
        raise SystemExit(f"HATA (tek-degisken ihlali): egitim hattinda tek RandAugment + ColorJitter yok: {adlar}")
    i_ra, i_cj = adlar.index("RandAugment"), adlar.index("ColorJitter")
    i_flip = max([i for i, n in enumerate(adlar) if n in ("RandomHorizontalFlip", "RandomVerticalFlip")], default=0)
    if not (i_flip < i_ra < i_cj) or i_ra != i_flip + 1 or i_cj != i_ra + 1:
        raise SystemExit(f"HATA: beklenmeyen sira {adlar} (RRC/flip -> RandAugment -> ColorJitter bekleniyor)")
    ops = [o.name for o in tf.transforms[i_ra].ops]
    foto = [o for o in ops if any(o.startswith(f) for f in FOTOMETRIK)]
    if ops != GEO or foto:
        raise SystemExit(f"HATA (tek-degisken ihlali): RandAugment islemleri {ops} != {GEO} (fotometrik: {foto})")
    return adlar, i_ra, i_cj


def artirma_geo_randaug_m9(args, data_cfg):
    from torchvision import transforms as T
    temel = ebeveyn_hatti(args, data_cfg)
    lst = list(temel.transforms)
    adlar0 = [type(t).__name__ for t in lst]
    i_flip = max([i for i, n in enumerate(adlar0) if n in ("RandomHorizontalFlip", "RandomVerticalFlip")])
    ra = geo_randaugment(args, data_cfg)
    tf = T.Compose(lst[:i_flip + 1] + [ra] + lst[i_flip + 1:])
    adlar, i_ra, i_cj = hat_denetle(tf)
    o0 = ra.ops[0]
    meta = {"varyant": VARYANT, "artirma": ARTIRMA_ADI, "auto_augment": AA_DIZGE, "islem_kumesi": GEO,
            "fabrika": "timm.data.auto_augment.rand_augment_transform(transforms=GEO) + "
                       "transforms_imagenet_train(auto_augment=None) ebeveyn hatti",
            "aa_params": {k: (getattr(v, "name", str(v)) if k == "interpolation" else v) for k, v in aa_params_timm(args.img, data_cfg).items()},
            "randaugment_n_islem": int(ra.num_layers), "randaugment_islemler": [o.name for o in ra.ops],
            "randaugment_buyukluk": o0.magnitude, "randaugment_buyukluk_std": o0.magnitude_std,
            "randaugment_p": o0.prob, "randaugment_kwargs": {k: str(v) for k, v in o0.kwargs.items()},
            "color_jitter": str(tf.transforms[i_cj]), "egitim_hatti": str(tf), "hat_sirasi": adlar}
    print(f"[h08] egitim hatti: {adlar}")
    print(f"[h08] RandAugment n={ra.num_layers} m={o0.magnitude} mstd={o0.magnitude_std} p={o0.prob} "
          f"islemler={meta['randaugment_islemler']} aa_params={meta['aa_params']}")
    print(f"[h08] ColorJitter korundu: {tf.transforms[i_cj]}")
    if getattr(args, "run_dir", None):
        R.atomik_json(Path(args.run_dir) / "artirma_meta.json", meta)
    return tf


R.ARTIRMALAR[ARTIRMA_ADI] = artirma_geo_randaug_m9


def _bellek_yaz(rd, durum, hata=None):
    H05._bellek_yaz(rd, durum, hata)
    if not rd:
        return
    p = Path(rd) / "bellek_meta.json"
    try:
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))
            v["varyant"] = VARYANT
            v["kaydi_yazan"] = "h05-cozunurluk-384/kos.py:_bellek_yaz (varyant alani h08 sarmalayicisinca duzeltildi)"
            R.atomik_json(p, v)
    except Exception as e:
        print(f"[h08] UYARI: bellek_meta varyant alani duzeltilemedi: {e}")


def main():
    argv = sys.argv[1:]
    a = R.arguman_ayristir(argv)  # yalniz denetim icin (R.main ayni argv'yi yeniden ayristirir)
    if a.aug != ARTIRMA_ADI:
        raise SystemExit(f"HATA: h08 kosucusu '--aug {ARTIRMA_ADI}' ile cagrilmali (aksi halde ebeveyn H05 kosulur — plasebo)")
    if a.img != H05.IMG or "--img" not in argv:
        raise SystemExit(f"HATA: h08'in ebeveyni H05: '--img {H05.IMG}' zorunlu (aksi halde iki degisken degisir)")
    if a.loss != H05.H01.KAYIP_ADI:
        raise SystemExit(f"HATA: h08'in ebeveyni H05: '--loss {H05.H01.KAYIP_ADI}' zorunlu")
    if a.sampler != "yok" or a.zamanlayici != "sabit" or a.isinma_epoch:
        raise SystemExit(f"HATA: h08 yalniz artirma hattini degistirir (sampler={a.sampler}, "
                         f"zamanlayici={a.zamanlayici}, isinma={a.isinma_epoch})")
    H05.onbellek_denetle(a.onbellek)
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
