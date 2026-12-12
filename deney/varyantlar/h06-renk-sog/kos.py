#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h06-renk-sog/kos.py — H06 varyant kosucusu (hipotezler/H06.md; KOSULLU kart — tam asama ayri kuyrukta).

Ebeveyn: h01-la-kayip (LA-kayip tau=1). Ebeveynden TEK fark: egitim VE degerlendirme donusumlerinin EN BASINA
(onbellekten okunan 341x256 goruntuye, RRC/squash'tan once) deterministik Shades of Gray renk sabitligi (p=6):
    e_c = (ort_x I_c(x)^6)^(1/6),  g_c = 1 / (sqrt(3) * e_c/||e||),  I'_c = clip(I_c * g_c, 0, 255)
(gama yok; Gessert ve ark. ISIC 2018/2019 hatti). Goruntu-basina, yalniz o goruntunun piksellerinden — train
istatistigi yok, sizinti yolu yok. Artirma (RRC, flip, CJ 0.2), kayip, optimizasyon, 224 px, onbellek_256 ayni.

Uygulama: `rakip_kos.ARTIRMALAR["standart_sog"] = Compose([ShadesOfGray(6), artirma_standart])` (import aninda);
degerlendirme yolu icin `rakip_kos.degerlendirme_donusumu` modul ozniteligi main() icinde sarilir
(`degerlendirme_yamala`) — rakip_kos.main() adi cagri aninda modul sozlugunden cozdugu icin monkey-patch yeterli.
Yama import aninda DEGIL main()'de yapilir: ayni surecte H04/H05 birim kontrolleri ebeveyn degerlendirme hattini gorur.
Ebeveyn kaybi varyantlar/h01-la-kayip/kos.py'den modul olarak yuklenir (kopya yok).
scripts/rakip_kos.py ve rakip/ DEGISTIRILMEZ. Yeni argparse argumani YOK.

Kosum (WS kokunden; ebeveynle ayni argumanlar + tek arguman):
    python varyantlar/h06-renk-sog/kos.py <H01 argumanlari, --loss la_tau1 dahil> --aug standart_sog
Log: egitim/degerlendirme dizgelerinin ilk ogesi `ShadesOfGray(p=6)`; ayrica 8 val goruntusunun SoG oncesi/sonrasi
kanal ortalamalari (plasebo denetimi, kart yan-etki (8)). Ek cikti: {RUN_DIR}/sog_meta.json.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

H01_YOL = WS / "varyantlar" / "h01-la-kayip" / "kos.py"
ARTIRMA_ADI = "standart_sog"
P_NORM = 6


def ebeveyn_yukle():
    ad = "h01_la_kayip_kos"
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, H01_YOL)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    if R.KAYIPLAR.get(m.KAYIP_ADI) is not m.kayip_la_tau1:
        raise SystemExit("HATA: H01 kaybi rakip_kos.KAYIPLAR'a kaydolmadi")
    return m


H01 = ebeveyn_yukle()


def sog_kazanc(x, p=P_NORM):
    """x: (H,W,3) float32 [0,255]. Doner: kanal kazanci g (3,) — g_c = 1/(sqrt(3)*e_c/||e||)."""
    import numpy as np
    xn = x * (1.0 / 255.0)                        # olcek g'yi degistirmez (e/||e||), tasmayi onler
    if p == 6:
        x2 = xn * xn
        xp = x2 * x2 * x2
    else:
        xp = np.power(xn, p)
    e = np.power(xp.reshape(-1, 3).mean(axis=0, dtype=np.float64), 1.0 / p)
    nrm = float(np.sqrt((e * e).sum()))
    if not nrm > 0 or not np.all(e > 0):
        return np.ones(3, dtype=np.float64)       # tum-siyah kanal: tanimsiz -> kimlik
    return 1.0 / (math.sqrt(3.0) * (e / nrm))


class ShadesOfGray:
    """PIL RGB -> PIL RGB. Deterministik, goruntu-basina (istatistiksiz)."""

    def __init__(self, p: int = P_NORM):
        self.p = int(p)

    def __call__(self, im):
        import numpy as np
        from PIL import Image
        x = np.asarray(im.convert("RGB"), dtype=np.float32)
        g = sog_kazanc(x, self.p).astype(np.float32)
        y = np.clip(x * g[None, None, :], 0.0, 255.0)
        return Image.fromarray(np.rint(y).astype(np.uint8))

    def __repr__(self):
        return f"ShadesOfGray(p={self.p})"


def artirma_standart_sog(args, data_cfg):
    from torchvision import transforms
    return transforms.Compose([ShadesOfGray(P_NORM), R.artirma_standart(args, data_cfg)])


R.ARTIRMALAR[ARTIRMA_ADI] = artirma_standart_sog
_ORIJINAL_DEGER = R.degerlendirme_donusumu


def degerlendirme_sog(args, data_cfg):
    from torchvision import transforms
    return transforms.Compose([ShadesOfGray(P_NORM), _ORIJINAL_DEGER(args, data_cfg)])


def degerlendirme_yamala():
    R.degerlendirme_donusumu = degerlendirme_sog


def saglik_logu(a, n=8):
    """8 val goruntusunun SoG oncesi/sonrasi kanal ortalamalari (gri-dunya yonu: sonrasi kanallar birbirine yakin)."""
    import numpy as np
    from PIL import Image
    try:
        bek = None
        js = Path(a.splits) / "isic2018_seed42.json"
        if a.hash_dogrula and js.exists():
            import json
            bek = json.loads(js.read_text(encoding="utf-8")).get("dosyalar", {})
        va = R.split_oku(Path(a.splits), "val", bek)[:n]
        sog = ShadesOfGray(P_NORM)
        satir = []
        if a.onbellek:
            import csv
            with open(Path(a.onbellek) / "indeks.csv", encoding="utf-8", newline="") as f:
                idx = {r["image_id"]: int(r["satir"]) for r in csv.DictReader(f)}
            arr = np.load(Path(a.onbellek) / "goruntuler_u8.npy", mmap_mode="r")
            ims = [Image.fromarray(np.array(arr[idx[r["image_id"]]])) for r in va]
        else:
            ims = [Image.open(Path(a.veri_kok) / r["yol"]).convert("RGB") for r in va]
        on_ayr, son_ayr = [], []
        for r, im in zip(va, ims):
            o = np.asarray(im, dtype=np.float64).reshape(-1, 3).mean(0)
            s = np.asarray(sog(im), dtype=np.float64).reshape(-1, 3).mean(0)
            on_ayr.append(float(o.max() - o.min()))
            son_ayr.append(float(s.max() - s.min()))
            satir.append({"image_id": r["image_id"], "once_RGB": [round(float(v), 1) for v in o], "sonra_RGB": [round(float(v), 1) for v in s]})
            print(f"[h06] SoG saglik {r['image_id']}: kanal ort once={[round(float(v), 1) for v in o]} sonra={[round(float(v), 1) for v in s]}")
        print(f"[h06] SoG saglik ozet: kanal-arasi (max-min) ort once={np.mean(on_ayr):.1f} sonra={np.mean(son_ayr):.1f} "
              f"(gri-dunya yonu: sonra < once beklenir)")
        if a.run_dir:
            Path(a.run_dir).mkdir(parents=True, exist_ok=True)
            R.atomik_json(Path(a.run_dir) / "sog_meta.json", {
                "varyant": "h06-renk-sog", "p": P_NORM, "konum": "egitim+degerlendirme hattinin ilk ogesi (RRC/squash oncesi)",
                "formul": "e_c=(mean I_c^p)^(1/p); g_c=1/(sqrt3*e_c/||e||); I'=clip(I*g,0,255) -> rint -> uint8",
                "saglik_8_val": satir, "kanal_arasi_fark_once_ort": float(np.mean(on_ayr)),
                "kanal_arasi_fark_sonra_ort": float(np.mean(son_ayr))})
    except Exception as e:  # log denetimi; kosumu bozmaz ama gorunur
        print(f"[h06] UYARI: SoG saglik logu uretilemedi: {type(e).__name__}: {e}")


def _arg(ad):
    return sys.argv[sys.argv.index(ad) + 1] if ad in sys.argv and sys.argv.index(ad) + 1 < len(sys.argv) else None


def main():
    if _arg("--aug") != ARTIRMA_ADI:
        raise SystemExit(f"HATA: h06 kosucusu '--aug {ARTIRMA_ADI}' ile cagrilmali (aksi halde ebeveyn kosulur — plasebo)")
    if _arg("--loss") != H01.KAYIP_ADI:
        raise SystemExit(f"HATA: h06'nin ebeveyni H01: '--loss {H01.KAYIP_ADI}' zorunlu")
    degerlendirme_yamala()
    a = R.arguman_ayristir(sys.argv[1:])
    print(f"[h06] Shades of Gray p={P_NORM}: egitim + degerlendirme hattinin ilk ogesi; degerlendirme yamasi etkin "
          f"(rakip_kos.degerlendirme_donusumu -> {R.degerlendirme_donusumu.__name__})")
    saglik_logu(a)
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
