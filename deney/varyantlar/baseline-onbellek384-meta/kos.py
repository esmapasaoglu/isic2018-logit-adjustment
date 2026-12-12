#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline-onbellek384-meta/kos.py — K5 ABLASYON: METADATA'LI ADALET KOLU (H09 karti "Ablasyon plani (a)"; M3; KART DEGIL,
karar uretmez). sonuclar/k5-protokol.md P2'nin referans kolu.

Ebeveyn: B384 = `baseline-onbellek384` (scripts/rakip_kos.py baseline komutu AYNEN + --onbellek onbellek_384). Ebeveynden TEK
fark: H09'un metadata dali (yas/cinsiyet/konum; 2 x [Linear 256 -> BN1d -> ReLU -> Dropout 0.4], egitimde grup basina p=0.1
eksik maskesi; bas Linear(1280 + 256, 7)). Kayip = rakip_kos.KAYIPLAR['ce'] (duz nn.CrossEntropyLoss, agirliksiz, label
smoothing yok), optimizer/zamanlayici/artirma/img 224/b32/20 ep/secim kurali rakip_kos.py varsayilanlari.

Neden ayri kosucu (H09 kos.py dogrudan kullanilamaz): H09 kos.py '--img 224'te K sarmalayicisinin main()'ini cagirir; o da
'--loss la_tau1' zorunlu kilar (SystemExit). Bu yuzden en kucuk dogru yol: H09 modulunu MODUL olarak yukle (kodlayici, yamalar,
meta_config, GECERSIZ korumalari, maskeli degerlendirme AYNEN) ve ebeveyn main() yerine rakip_kos.main(argv)'i cagir —
yani "B384 komutu + H09 yamalari". Kopya kod yok.
Korumalar (SystemExit): --loss ce ve --img 224 ACIKCA; diger tum egitim argumanlari rakip_kos varsayilanlari (model, batch,
optim adam, lr 1e-4, wd 0, sabit lr, RRC 0.08-1.0, flip 0.5/0.5, CJ 0.2, drop 0, sampler yok, aug standart, metadata yok);
onbellek 384 (H05.onbellek_denetle); R.KAYIPLAR['ce'] is R.kayip_ce; H09 GECERSIZ korumalari (18 oznitelik, val yas-eksik <= %2,
param > 4 016 515, ilk batch metadata sifir degil).
Ciktilar: rakip_kos ciktilari + meta_config.json, metadata_degerlendirme.json (tam / tum-maskeli / yas-maskeli), bellek_meta.json.
scripts/rakip_kos.py, varyantlar/h09-metadata-fuzyon/kos.py ve rakip/ DEGISTIRILMEZ.

Kosum (WS kokunden; B384 argumanlari + --loss ce --img 224):
    python varyantlar/baseline-onbellek384-meta/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> \
       --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2 --loss ce --img 224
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

H09_YOL = WS / "varyantlar" / "h09-metadata-fuzyon" / "kos.py"
VARYANT = "baseline-onbellek384-meta"
IMG = 224
# rakip_kos varsayilanindan farkli olabilecek (egitimi degistirmeyen ya da asama/yol) argumanlar
SERBEST = {"veri_kok", "splits", "onbellek", "run_dir", "out", "seed", "asama", "epoch", "max_ornek", "max_val", "cihaz",
           "workers", "amp", "ckpt", "hash_dogrula", "timm_surum_kontrol", "progress_her", "eval_batch"}


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


H09 = modul_yukle("h09_metadata_fuzyon_kos", H09_YOL)  # import aninda K/H05/H01 de yuklenir (la_tau1 kaydi; 'ce' degismez)
H05 = H09.H05


def rakip_farki(a):
    """rakip_kos varsayilanlarindan farkli egitim argumanlari (SERBEST disi) -> {ad: (varsayilan, verilen)}."""
    v = vars(R.arguman_ayristir(["--run-dir", "_"]))
    return {k: (v[k], x) for k, x in vars(a).items() if k not in SERBEST and v.get(k) != x}


def denetle(argv):
    a = R.arguman_ayristir(argv)
    if "--img" not in argv or a.img != IMG:
        raise SystemExit(f"HATA: {VARYANT} '--img {IMG}' ile ACIKCA cagrilmali (verilen {a.img})")
    if "--loss" not in argv or a.loss != "ce":
        raise SystemExit(f"HATA: {VARYANT} rakip kaybiyla kosar: '--loss ce' ACIKCA (verilen {a.loss})")
    f = rakip_farki(a)
    if f:
        raise SystemExit(f"HATA: {VARYANT} B384'ten yalniz metadata dalinda farkli olmali; rakip varsayilanindan farkli: {f}")
    if R.KAYIPLAR.get("ce") is not R.kayip_ce:
        raise SystemExit("HATA: rakip_kos.KAYIPLAR['ce'] degistirilmis")
    H05.onbellek_denetle(a.onbellek)  # kisa kenar 384 / [512, 384] / tamam
    return a


def main():
    argv = sys.argv[1:]
    a = denetle(argv)
    splits, beklenen = H09.splitler(a)
    kd = H09.MetaKodlayici(R.split_oku(splits, "train", beklenen))
    if kd.boyut != H09.META_BOYUT:
        raise SystemExit(f"HATA (GECERSIZ): oznitelik sayisi {kd.boyut} != {H09.META_BOYUT}")
    mc = H09.meta_config_yaz(a, kd, VARYANT, {"ebeveyn": "baseline-onbellek384 (scripts/rakip_kos.py, duz CE)",
                                               "kayip": "rakip_kos.KAYIPLAR['ce'] = nn.CrossEntropyLoss()"})
    if mc["val_yas_eksik_orani"] > H09.VAL_YAS_EKSIK_UST:
        raise SystemExit(f"HATA (GECERSIZ): val yas-eksik orani {mc['val_yas_eksik_orani']:.4f} > {H09.VAL_YAS_EKSIK_UST}")
    print(f"[b384-meta] varyant={VARYANT} ebeveyn=B384 (rakip_kos.py duz CE + onbellek_384); tek fark: metadata dali "
          f"({kd.boyut} oznitelik, p_eksik={H09.P_EKSIK}); loss={a.loss} img={a.img}")
    durum, hata = "basladi", None
    with H09.yamalar(kd) as durum_model:
        try:
            rc = R.main(argv)
            durum = "bitti"
        except BaseException as e:
            durum, hata = "hata", f"{type(e).__name__}: {e}"
            if not isinstance(e, SystemExit):
                traceback.print_exc()
            raise
        finally:
            H05._bellek_yaz(a.run_dir, durum, hata)
            H09._sonradan_duzelt(a.run_dir, VARYANT, durum_model, hata)
    mt = json.loads((Path(a.run_dir) / "metrics.json").read_text(encoding="utf-8"))
    if int(mt.get("param_sayisi", 0)) <= H09.PARAM_K:
        raise SystemExit(f"HATA (GECERSIZ): metrics param_sayisi {mt.get('param_sayisi')} <= {H09.PARAM_K}")
    try:
        H09.maskeli_degerlendirme(a, kd, VARYANT)
    except Exception as e:  # yalniz rapor
        traceback.print_exc()
        R.atomik_json(Path(a.run_dir) / "metadata_degerlendirme.json", {"varyant": VARYANT, "hata": f"{type(e).__name__}: {e}"})
    return rc


if __name__ == "__main__":
    sys.exit(main())
