#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h09-metadata-fuzyon/kos.py — H09 varyant kosucusu (hipotezler/H09.md "Uygulama notu").

Ebeveyn: K = h05-abl-a-onbellek384-img224 (LA-kayip tau=1 + onbellek_384 + --img 224). Ebeveynden TEK fark: modele
yas / cinsiyet / anatomik konum metadata dali eklenir (Gessert 2020 tarifi):
    meta_dal = 2 x [Linear 256 -> BatchNorm1d -> ReLU -> Dropout 0.4]   (girdi 18 boyut)
    bas      = Linear(1280 + 256, 7)                                    (B0 GAP oznitelik + metadata dali; ek FC YOK)
egitimde oznitelik GRUBU basina p=0.1 "eksik" maskelemesi (yas -> [0, yas_eksik=1]; cinsiyet -> [0,0]; konum -> tum-sifir);
val / resmi_val'de maskeleme yok (resmi_val metadata'sizdir -> tum-eksik kodlama, yalniz rapor).
Goruntu hatti, kayip, optimizasyon, onbellek, 20 epoch, secim kurali K ile aynidir; argv K'nin argv'si AYNEN.

Uygulama (scripts/rakip_kos.py DEGISTIRILMEDEN; yeni argparse argumani YOK, --metadata kancasi genisletilmez):
  * K sarmalayicisi (varyantlar/h05-abl-a-onbellek384-img224/kos.py) MODUL olarak yuklenir ve onun main()'i CAGRILIR —
    K'nin denetimleri (--img 224 acik, --loss la_tau1, aug/sampler/zamanlayici, onbellek 384) aynen uygulanir.
    Yedek modda (ebeveyn H05; argv '--img 384') H05 sarmalayicisinin main()'i cagrilir (varyant h09-metadata-fuzyon-384).
  * Ebeveyn main() suresince iki global ad gecici olarak degistirilir (finally'de geri alinir):
      R.LezyonVeriOnbellek -> MetaVeriOnbellek (alt sinif; __getitem__ goruntu donusumunden SONRA 4. kanal ekler:
                              kanal 3 sifir, yalniz [3, 0, :18] = metadata vektoru)
      timm.create_model    -> gercek B0 num_classes=0 ile kurulur ve MetaFuzyon ile sarilir (pretrained_cfg aktarilir)
    R.main() `Veri` lambda'sinda ve `timm.create_model(...)` cagrisinda adlari cagri aninda cozer.
  * Kodlama sozlugu (konum kategorileri) ve yas ort./std YALNIZ data/splits/train.csv'den; val metadata'si val.csv
    satirlarindan (R.split_oku'nun dondurdugu satirlar, image_id ile ayni satir). Okunan sutunlar YALNIZ
    'age', 'sex', 'localization' (+ R'nin kendi okudugu image_id / label_idx). Kaynak/edinim sutunlari OKUNMAZ.
  * Maske RNG'si numpy (DataLoader iscisinde rakip_kos.worker_tohum ile tohumlanir; workers=0'da tohumla(seed));
    goruntu artirmasi python-random / torch RNG'si kullandigindan ilk 3 kanal K ile ayni kalir (birim kontrol).
  * Kosum sonu (ayni surec, basari durumunda): ckpt/best.pt yuklenir, val uc kez degerlendirilir (tam / tum-maskeli /
    yas-maskeli) -> {RUN_DIR}/metadata_degerlendirme.json (metrics.json'a GIRMEZ; test anahtari yok).
  * Ek ciktilar: meta_config.json (oznitelik listesi, sozluk, yas ort./std, eksik oranlari, ilk batch denetimi),
    bellek_meta.json (varyant = h09-metadata-fuzyon[-384]), kayip_meta.json (H01).
  * GECERSIZ korumalari (SystemExit): val yas-eksik orani > %2 (birlestirme hatasi), oznitelik sayisi != 18,
    model MetaFuzyon degil / param_sayisi <= 4 016 515 (dal devreye girmemis), ilk egitim batch'inde metadata tum-sifir.
scripts/rakip_kos.py, scripts/onbellek_olustur.py, varyantlar/h05-abl-a-onbellek384-img224/kos.py ve rakip/ DEGISTIRILMEZ.

Kosum (WS kokunden; K argumanlari AYNEN):
    python varyantlar/h09-metadata-fuzyon/kos.py <K argumanlari; --onbellek .../onbellek_384 --loss la_tau1 --img 224>
Yedek mod (ebeveyn H05):
    python varyantlar/h09-metadata-fuzyon/kos.py <H05 argumanlari; --onbellek .../onbellek_384 --loss la_tau1 --img 384>
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

K_YOL = WS / "varyantlar" / "h05-abl-a-onbellek384-img224" / "kos.py"
VARYANT = {224: "h09-metadata-fuzyon", 384: "h09-metadata-fuzyon-384"}
META_SUTUNLAR = ("age", "sex", "localization")  # okunan TEK metadata sutunlari
CINSIYET = ("male", "female")
EKSIK_DEGERLER = ("", "unknown", "nan", "none")
P_EKSIK = 0.1
META_BOYUT = 18
GIZLI = 256
DROPOUT = 0.4
PARAM_K = 4016515
VAL_YAS_EKSIK_UST = 0.02


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


K = modul_yukle("h05_abl_a_kos", K_YOL)  # import aninda H05 (h05_cozunurluk_384_kos) ve H01'i de yukler
H05 = K.H05
H01 = K.H01
if R.KAYIPLAR.get(H01.KAYIP_ADI) is not H01.kayip_la_tau1:
    raise SystemExit("HATA: H01 kaybi rakip_kos.KAYIPLAR'a kaydolmadi (farkli rakip_kos modulu?)")

LezyonVeriOnbellek_ORIJINAL = R.LezyonVeriOnbellek


# ───────────────────────── metadata kodlama ─────────────────────────
def _deger(r, sutun):
    v = r.get(sutun)
    v = "" if v is None else str(v).strip()
    return "" if v.lower() in EKSIK_DEGERLER else v


def _yas(r):
    v = _deger(r, "age")
    if not v:
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


class MetaKodlayici:
    """Sozluk ve yas ort./std YALNIZ train satirlarindan. 18 boyut: yas_z, yas_eksik, sex_male, sex_female, loc_<k>."""

    def __init__(self, train_satirlar):
        import numpy as np
        yaslar = [y for y in (_yas(r) for r in train_satirlar) if y is not None]
        self.yas_ort = float(np.mean(yaslar))
        self.yas_std = float(np.std(yaslar))
        self.konumlar = sorted({_deger(r, "localization") for r in train_satirlar} - {""})
        self.oznitelikler = (["yas_z", "yas_eksik"] + [f"sex_{c}" for c in CINSIYET]
                             + [f"loc_{c}" for c in self.konumlar])
        self.gruplar = {"yas": [0, 1], "cinsiyet": [2, 3], "konum": list(range(4, len(self.oznitelikler)))}
        self.n_train = len(train_satirlar)
        self.n_train_yas_eksik = len(train_satirlar) - len(yaslar)

    @property
    def boyut(self):
        return len(self.oznitelikler)

    def kodla(self, r):
        import numpy as np
        v = np.zeros(self.boyut, dtype=np.float32)
        y = _yas(r)
        if y is None:
            v[1] = 1.0
        else:
            v[0] = (y - self.yas_ort) / self.yas_std
        s = _deger(r, "sex")
        if s in CINSIYET:
            v[2 + CINSIYET.index(s)] = 1.0
        k = _deger(r, "localization")
        if k in self.konumlar:  # 'unknown' / bos / train'de gorulmeyen -> tum sifir
            v[4 + self.konumlar.index(k)] = 1.0
        return v

    def maskele(self, v, grup):
        v = v.copy()
        for i in self.gruplar[grup]:
            v[i] = 0.0
        if grup == "yas":
            v[1] = 1.0
        return v

    def ozet(self):
        return {"oznitelikler": self.oznitelikler, "boyut": self.boyut, "yas_ort_train": self.yas_ort,
                "yas_std_train": self.yas_std, "konum_sozlugu_train": self.konumlar, "cinsiyet": list(CINSIYET),
                "eksik_kodlama": {"yas": "yas_z=0, yas_eksik=1", "cinsiyet": "[0,0]", "konum": "tum sifir",
                                  "eksik_sayilan_degerler": list(EKSIK_DEGERLER)},
                "gruplar": self.gruplar, "kaynak_sozluk": "data/splits/train.csv", "okunan_sutunlar": list(META_SUTUNLAR),
                "n_train": self.n_train, "n_train_yas_eksik": self.n_train_yas_eksik}


def egitim_donusumu_mu(donusum):
    return any(type(t).__name__.startswith("RandomResizedCrop") for t in getattr(donusum, "transforms", []))


class MetaVeriOnbellek(LezyonVeriOnbellek_ORIJINAL):
    """rakip_kos.LezyonVeriOnbellek + 4. kanal: [3, 0, :18] = metadata. Egitim donusumunde grup basina p=0.1 maske."""
    kodlayici: MetaKodlayici | None = None

    def __init__(self, satirlar, onbellek, donusum, mod=None):
        super().__init__(satirlar, onbellek, donusum)
        import numpy as np
        if MetaVeriOnbellek.kodlayici is None:
            raise SystemExit("HATA: MetaVeriOnbellek.kodlayici kurulmadi")
        kd = MetaVeriOnbellek.kodlayici
        self.kd = kd  # ornek ozniteligi: spawn'li DataLoader iscilerinde de tasinir (pickle)
        self.egitim = egitim_donusumu_mu(donusum)
        self.mod = mod or ("egitim_maskeli" if self.egitim else "tam")
        self.meta = np.stack([kd.kodla(r) for r in satirlar]) if satirlar else np.zeros((0, kd.boyut), np.float32)

    def meta_vektoru(self, i):
        import numpy as np
        kd = self.kd
        v = self.meta[i]
        if self.mod == "egitim_maskeli":
            for g in kd.gruplar:
                if np.random.random() < P_EKSIK:
                    v = kd.maskele(v, g)
        elif self.mod == "hepsi_maskeli":
            for g in kd.gruplar:
                v = kd.maskele(v, g)
        elif self.mod == "yas_maskeli":
            v = kd.maskele(v, "yas")
        elif self.mod in ("cinsiyet_maskeli", "konum_maskeli"):  # K5 (yalniz degerlendirme; yas_maskeli kalibi)
            v = kd.maskele(v, self.mod[: -len("_maskeli")])
        return v

    def __getitem__(self, i):
        import torch
        x, y = super().__getitem__(i)  # goruntu donusumu ONCE (K ile ayni RNG tuketimi)
        v = self.meta_vektoru(i)
        kanal = torch.zeros((1,) + tuple(x.shape[1:]), dtype=x.dtype)
        kanal[0, 0, : len(v)] = torch.from_numpy(v.astype("float32"))
        return torch.cat([x, kanal], 0), y


# ───────────────────────── model ─────────────────────────
def meta_fuzyon_sinifi():
    import torch
    import torch.nn as nn

    class MetaFuzyon(nn.Module):
        def __init__(self, govde, n_sinif, n_meta=META_BOYUT):
            super().__init__()
            self.govde = govde
            self.n_meta = n_meta
            self.meta_dal = nn.Sequential(
                nn.Linear(n_meta, GIZLI), nn.BatchNorm1d(GIZLI), nn.ReLU(inplace=True), nn.Dropout(DROPOUT),
                nn.Linear(GIZLI, GIZLI), nn.BatchNorm1d(GIZLI), nn.ReLU(inplace=True), nn.Dropout(DROPOUT))
            self.bas = nn.Linear(govde.num_features + GIZLI, n_sinif)
            self.pretrained_cfg = getattr(govde, "pretrained_cfg", {})
            self.default_cfg = self.pretrained_cfg
            self.num_classes = n_sinif
            self._ilk_batch = None

        def forward(self, x):
            img = x[:, :3]
            m = x[:, 3, 0, : self.n_meta].float()
            if self.training and self._ilk_batch is None:
                sifirdan_farkli = float((m.abs().sum(1) > 0).float().mean())
                self._ilk_batch = {"batch": int(x.shape[0]), "metadata_sifirdan_farkli_satir_orani": sifirdan_farkli,
                                   "yas_eksik_orani": float((m[:, 1] > 0.5).float().mean())}
                print(f"[h09] ilk egitim batch'i: {self._ilk_batch}")
                if sifirdan_farkli == 0.0:
                    raise SystemExit("HATA (plasebo): ilk egitim batch'inde metadata vektoru tum-sifir")
            f = self.govde(img)
            g = self.meta_dal(m)
            return self.bas(torch.cat([f, g.to(f.dtype)], 1))

    return MetaFuzyon


def model_kur(create_model_orijinal, model_adi, pretrained, num_classes, **kw):
    govde = create_model_orijinal(model_adi, pretrained=pretrained, num_classes=0, **kw)
    return meta_fuzyon_sinifi()(govde, num_classes)


@contextmanager
def yamalar(kodlayici):
    """R.main suresince: R.LezyonVeriOnbellek -> MetaVeriOnbellek, timm.create_model -> MetaFuzyon sarmalayici."""
    import timm
    orijinal_cm = timm.create_model
    durum = {"model": None}

    def create_model_meta(model_name, pretrained=False, num_classes=None, **kw):
        m = model_kur(orijinal_cm, model_name, pretrained, num_classes, **kw)
        p = sum(x.numel() for x in m.parameters())
        if p <= PARAM_K:
            raise SystemExit(f"HATA (plasebo): param_sayisi {p} <= {PARAM_K} (metadata dali devreye girmedi)")
        print(f"[h09] model: MetaFuzyon(B0 num_classes=0 [{m.govde.num_features}] + meta_dal 2x{GIZLI} BN ReLU "
              f"Dropout{DROPOUT} -> Linear({m.govde.num_features + GIZLI}, {num_classes})); param_sayisi={p} "
              f"(K {PARAM_K}; fark {p - PARAM_K:+d})")
        durum["model"] = m
        return m

    MetaVeriOnbellek.kodlayici = kodlayici
    R.LezyonVeriOnbellek = MetaVeriOnbellek
    timm.create_model = create_model_meta
    try:
        yield durum
    finally:
        R.LezyonVeriOnbellek = LezyonVeriOnbellek_ORIJINAL
        timm.create_model = orijinal_cm


# ───────────────────────── yardimcilar ─────────────────────────
def splitler(a):
    splits = Path(a.splits)
    beklenen = None
    if a.hash_dogrula:
        beklenen = json.loads((splits / "isic2018_seed42.json").read_text(encoding="utf-8")).get("dosyalar", {})
    return splits, beklenen


def meta_config_yaz(a, kd, varyant, ek=None):
    splits, beklenen = splitler(a)
    va = R.split_oku(splits, "val", beklenen)
    rv = R.split_oku(splits, "resmi_val", beklenen)
    va_n = R.tabakali_alt_kume(va, a.max_val)
    val_yas_eksik = sum(1 for r in va if _yas(r) is None) / max(len(va), 1)
    veri = dict(kd.ozet())
    veri.update({"varyant": varyant, "p_eksik_egitim": P_EKSIK, "maske_birimi": "oznitelik grubu (yas, cinsiyet, konum)",
                 "maske_val_resmi_val": "yok", "val_kaynagi": "data/splits/val.csv (image_id ile ayni satir)",
                 "n_val": len(va), "n_val_kullanilan": len(va_n), "val_yas_eksik_orani": val_yas_eksik,
                 "val_yas_eksik_kullanilan": sum(1 for r in va_n if _yas(r) is None) / max(len(va_n), 1),
                 "resmi_val_tum_eksik_orani": sum(1 for r in rv if not any(kd.kodla(r)[[0, 2, 3] + kd.gruplar["konum"]]))
                 / max(len(rv), 1),
                 "meta_dal": f"2 x [Linear {GIZLI} -> BatchNorm1d -> ReLU -> Dropout {DROPOUT}]",
                 "bas": "Linear(1280 + 256, 7)", "tasima": "4. kanal [3, 0, :18]", "zaman": datetime.now().isoformat(timespec="seconds")})
    if ek:
        veri.update(ek)
    if a.run_dir:
        Path(a.run_dir).mkdir(parents=True, exist_ok=True)
        R.atomik_json(Path(a.run_dir) / "meta_config.json", veri)
    return veri


def maskeli_degerlendirme(a, kd, varyant):
    """En iyi ckpt ile val: tam / tum-maskeli / yas-maskeli. Yalniz rapor -> metadata_degerlendirme.json."""
    import numpy as np  # noqa: F401
    import timm
    import torch
    from timm.data import resolve_data_config
    rd = Path(a.run_dir)
    ck = rd / "ckpt" / "best.pt"
    if not ck.exists():
        raise FileNotFoundError(f"{ck} yok (--no-ckpt?)")
    cihaz = torch.device("cuda:0" if a.cihaz == "cuda" else "cpu")
    amp = bool(a.amp and cihaz.type == "cuda")
    model = model_kur(timm.create_model, a.model, False, len(R.SINIFLAR), drop_rate=a.drop_rate,
                      drop_path_rate=a.drop_path_rate)
    durum = torch.load(ck, map_location="cpu")
    model.load_state_dict(durum["state_dict"])
    model.to(cihaz)
    if cihaz.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    data_cfg = resolve_data_config({}, model=model)
    tf = R.degerlendirme_donusumu(a, data_cfg)
    splits, beklenen = splitler(a)
    va = R.tabakali_alt_kume(R.split_oku(splits, "val", beklenen), a.max_val)
    nw = a.workers if a.workers >= 0 else 0
    MetaVeriOnbellek.kodlayici = kd
    out = {"varyant": varyant, "ckpt_epoch": durum.get("epoch"), "n_val": len(va), "kaynak": "val.csv (en iyi ckpt)",
           "not": "yalniz rapor; metrics.json'a girmez; maskeler: hepsi = yas/cinsiyet/konum eksik, yas = yalniz yas eksik"}
    for mod, ad in (("tam", ""), ("hepsi_maskeli", "_meta_maskeli"), ("yas_maskeli", "_yas_maskeli")):
        ds = MetaVeriOnbellek(va, Path(a.onbellek), tf, mod=mod)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.eval_batch, shuffle=False, num_workers=nw,
                                         pin_memory=(cihaz.type == "cuda"), worker_init_fn=R.worker_tohum)
        y, p = R.tahmin_et(model, dl, cihaz, amp)
        m = R.metrikler(y, p)
        out[f"val_bacc{ad}" if ad else "val_bacc_yeniden"] = m["bacc"]
        out[f"val_auc_makro{ad}" if ad else "val_auc_makro_yeniden"] = m["auc_makro"]
        out[f"val_recall_MEL{ad}" if ad else "val_recall_MEL_yeniden"] = m["recall"]["MEL"]
    mt = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    out["val_bacc_metrics"] = mt.get("val_bacc")
    out["yeniden_fark"] = out["val_bacc_yeniden"] - mt.get("val_bacc", float("nan"))
    R.atomik_json(rd / "metadata_degerlendirme.json", out)
    print(f"[h09] maskeli degerlendirme: tam(yeniden)={out['val_bacc_yeniden']:.4f} (metrics {mt.get('val_bacc'):.4f}) "
          f"tum-maskeli={out['val_bacc_meta_maskeli']:.4f} yas-maskeli={out['val_bacc_yas_maskeli']:.4f} -> "
          f"{rd / 'metadata_degerlendirme.json'}")
    return out


def _sonradan_duzelt(rd, varyant, durum_model, hata=None):
    if not rd:
        return
    p = Path(rd) / "bellek_meta.json"
    try:
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))
            v["varyant"] = varyant
            v["kaydi_yazan"] = "ebeveyn sarmalayicisinin _bellek_yaz'i (varyant alani h09 sarmalayicisinca duzeltildi)"
            R.atomik_json(p, v)
    except Exception as e:
        print(f"[h09] UYARI: bellek_meta varyant alani duzeltilemedi: {e}")
    try:
        mc = Path(rd) / "meta_config.json"
        if mc.exists():
            v = json.loads(mc.read_text(encoding="utf-8"))
            m = durum_model.get("model")
            v["ilk_egitim_batch"] = getattr(m, "_ilk_batch", None) if m is not None else None
            v["model_param_sayisi"] = sum(x.numel() for x in m.parameters()) if m is not None else None
            v["kosum_hatasi"] = hata
            R.atomik_json(mc, v)
    except Exception as e:
        print(f"[h09] UYARI: meta_config guncellenemedi: {e}")


def main():
    argv = sys.argv[1:]
    a = R.arguman_ayristir(argv)  # yalniz denetim icin (ebeveyn main() ayni argv'yi yeniden ayristirir)
    if a.img not in VARYANT or "--img" not in argv:
        raise SystemExit(f"HATA: h09 '--img 224' (ebeveyn K) ya da '--img 384' (yedek ebeveyn H05) ile ACIKCA cagrilmali "
                         f"(verilen {a.img})")
    if a.metadata != "yok":
        raise SystemExit("HATA: --metadata kancasi kullanilmaz (metadata yolu yalniz bu sarmalayicida)")
    varyant = VARYANT[a.img]
    ebeveyn = K if a.img == 224 else H05
    splits, beklenen = splitler(a)
    tr = R.split_oku(splits, "train", beklenen)
    kd = MetaKodlayici(tr)
    if kd.boyut != META_BOYUT:
        raise SystemExit(f"HATA (GECERSIZ): oznitelik sayisi {kd.boyut} != {META_BOYUT}: {kd.oznitelikler}")
    mc = meta_config_yaz(a, kd, varyant)
    if mc["val_yas_eksik_orani"] > VAL_YAS_EKSIK_UST:
        raise SystemExit(f"HATA (GECERSIZ): val yas-eksik orani {mc['val_yas_eksik_orani']:.4f} > {VAL_YAS_EKSIK_UST} "
                         f"(birlestirme hatasi)")
    print(f"[h09] varyant={varyant} ebeveyn={'K (h05-abl-a-onbellek384-img224)' if a.img == 224 else 'H05 (yedek)'}; "
          f"oznitelikler ({kd.boyut}) = {kd.oznitelikler}; yas ort/std (train) = {kd.yas_ort:.3f}/{kd.yas_std:.3f}; "
          f"val yas-eksik orani = {mc['val_yas_eksik_orani']:.4f}; p_eksik(egitim) = {P_EKSIK}")
    sys.argv = [sys.argv[0]] + argv
    hata = None
    with yamalar(kd) as durum_model:
        try:
            rc = ebeveyn.main()
        except BaseException as e:
            hata = f"{type(e).__name__}: {e}"
            raise
        finally:
            _sonradan_duzelt(a.run_dir, varyant, durum_model, hata)
    mt = json.loads((Path(a.run_dir) / "metrics.json").read_text(encoding="utf-8"))
    if int(mt.get("param_sayisi", 0)) <= PARAM_K:
        raise SystemExit(f"HATA (GECERSIZ): metrics param_sayisi {mt.get('param_sayisi')} <= {PARAM_K}")
    try:
        maskeli_degerlendirme(a, kd, varyant)
    except Exception as e:  # yalniz rapor: kosumu bozmaz, hata kaydedilir (log denetimi/ikincil isaretler)
        traceback.print_exc()
        R.atomik_json(Path(a.run_dir) / "metadata_degerlendirme.json", {"varyant": varyant, "hata": f"{type(e).__name__}: {e}"})
        print(f"[h09] UYARI: maskeli degerlendirme basarisiz: {e}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
