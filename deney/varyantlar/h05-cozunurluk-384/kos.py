#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
h05-cozunurluk-384/kos.py — H05 varyant kosucusu (hipotezler/H05.md).

Ebeveyn: h01-la-kayip (LA-kayip tau=1). Ebeveynden TEK fark: agin gordugu girdi cozunurlugu 224 -> 384 px
(egitim RRC ciktisi ve degerlendirme squash boyutu `--img 384`); bunu bilgi kaybi olmadan tasimak icin goruntu
onbellegi ayni betikle kisa kenar 256 -> 384 (`onbellek_384`, 512x384, bicubic). Model, kayip, artirma,
optimizasyon, b32, 20 ep, secim kurali ve seed'ler ebeveynle ayni.

Yeni kayit/kanca YOK: `--img` ve `--onbellek` rakip_kos.py'nin mevcut argumanlaridir. Bu kosucu yalniz
(1) ebeveyn kaybini (varyantlar/h01-la-kayip/kos.py) modul olarak yukler — kopyalanmaz,
(2) plasebo / yanlis-onbellek korumasi yapar: `--img 384` ve kisa kenari 384 olan bir `--onbellek` zorunlu
    (256'lik onbellekle --img 384 "cozunurluk" degil "interpolasyon" sinar — kartin degiskeni degil),
(3) `finally` blogunda tepe GPU bellegi ve cihaz adini {RUN_DIR}/bellek_meta.json'a yazar (CUDA OOM dahil).
scripts/rakip_kos.py, scripts/onbellek_olustur.py ve rakip/ DEGISTIRILMEZ.

Kosum (WS kokunden; ebeveynle ayni argumanlar, --onbellek degeri 384'luk klasor + tek arguman):
    python varyantlar/h05-cozunurluk-384/kos.py <H01 argumanlari, --loss la_tau1 dahil; --onbellek .../onbellek_384> --img 384
"""
from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))

import rakip_kos as R  # noqa: E402

H01_YOL = WS / "varyantlar" / "h01-la-kayip" / "kos.py"
IMG = 384
ONBELLEK_KISA = 384
ONBELLEK_BOYUT = [512, 384]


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


def onbellek_denetle(yol):
    """Kart on kosulu: onbellek.json tamam, kisa_kenar 384, boyut [512, 384]. Uymazsa kosum BASLAMAZ."""
    if not yol:
        raise SystemExit("HATA: h05 icin --onbellek <onbellek_384> zorunlu (JPEG yolu ebeveynle ayni kaynak hattini vermez)")
    mj = Path(yol) / "onbellek.json"
    if not mj.exists():
        raise SystemExit(f"HATA: {mj} yok — once: python scripts/onbellek_olustur.py ... --kisa-kenar {ONBELLEK_KISA}")
    m = json.loads(mj.read_text(encoding="utf-8"))
    if int(m.get("kisa_kenar", -1)) != ONBELLEK_KISA or list(m.get("boyut_wh", [])) != ONBELLEK_BOYUT or not m.get("tamam"):
        raise SystemExit(f"HATA: h05 onbellegi kisa_kenar={m.get('kisa_kenar')} boyut={m.get('boyut_wh')} tamam={m.get('tamam')}; "
                         f"beklenen {ONBELLEK_KISA} / {ONBELLEK_BOYUT} / True (256'lik onbellekle 384 = interpolasyon, kart degil)")
    print(f"[h05] onbellek denetimi GECTI: {yol} kisa_kenar={m['kisa_kenar']} boyut={m['boyut_wh']} "
          f"split_sha256={ {k: v[:12] for k, v in m.get('split_sha256', {}).items()} }")
    return m


def _bellek_yaz(rd, durum, hata=None):
    if not rd:
        return
    try:
        import torch
        cuda = torch.cuda.is_available()
        veri = {"varyant": "h05-cozunurluk-384", "durum": durum, "zaman": datetime.now().isoformat(timespec="seconds"),
                "cihaz": torch.cuda.get_device_name(0) if cuda else "cpu",
                "gpu_bellek_max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else 0.0,
                "gpu_bellek_max_reserved_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1) if cuda else 0.0,
                "gpu_toplam_mb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20, 1) if cuda else 0.0,
                "oom": bool(hata and ("OutOfMemory" in hata or "out of memory" in hata)), "hata": hata}
        Path(rd).mkdir(parents=True, exist_ok=True)
        R.atomik_json(Path(rd) / "bellek_meta.json", veri)
        print(f"[h05] bellek_meta: durum={durum} cihaz={veri['cihaz']} max_allocated={veri['gpu_bellek_max_allocated_mb']} MB "
              f"max_reserved={veri['gpu_bellek_max_reserved_mb']} MB oom={veri['oom']}")
    except Exception as e:  # bellek kaydi kosumu bozmaz
        print(f"[h05] UYARI: bellek_meta yazilamadi: {e}")


def main():
    argv = sys.argv[1:]
    a = R.arguman_ayristir(argv)  # yalniz denetim icin (R.main ayni argv'yi yeniden ayristirir)
    if a.img != IMG or "--img" not in argv:
        raise SystemExit(f"HATA: h05 kosucusu '--img {IMG}' ile cagrilmali (aksi halde ebeveyn kosulur — plasebo)")
    if a.loss != H01.KAYIP_ADI:
        raise SystemExit(f"HATA: h05'in ebeveyni H01: '--loss {H01.KAYIP_ADI}' zorunlu")
    if a.aug != "standart" or a.sampler != "yok":
        raise SystemExit(f"HATA: h05 yalniz cozunurlugu degistirir (aug={a.aug}, sampler={a.sampler})")
    onbellek_denetle(a.onbellek)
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
