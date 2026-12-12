#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur3_kuyruk_olustur.py — K4 tur 3 (ebeveyn H05 `h05-cozunurluk-384`) kademeli kuyruklarini SK/kuyruk.py `ekle`
arayuzuyle uretir (tur2_kuyruk_olustur.py ile ayni duzen). Komutlar WS-goreli (kosum.py cwd=WS ile kosar); yalniz
--veri-kok / --onbellek / --onbellek-384 mutlak yollari makineye ozeldir.

Her satir ebeveyninin komutuyla BIREBIR ayni argumanlari tasir; tek fark varyant kosucusu + kartin argumani
(scripts/tur3_birim_kontrol.py K4 satir satir denetler):
   H07   h07-cosine-lr                 ebeveyn H05 (tur2 satirlari)  + --zamanlayici cosine
   H08   h08-geometrik-ra              ebeveyn H05                   + --aug geo_randaug_m9
   A(a)  h05-abl-a-onbellek384-img224  H01 komutu (tur1 satirlari) + --onbellek <onbellek_384> + --img 224
                                       (= H05 komutu, --img 384 -> 224; kosucu farkli)
Planlar (beklenti dosyasi kuyruk/<ad>.beklenti.json kuyruktan ONCE yazilmis olmali; M8/K6):
  tur3   asama 1 DUMAN    <ad>-duman   seed 0     2 ep, 700/350: A(a), H07, H08                                (3)
         asama 2 ON-UCUS  ebeveyn-h05-onucus seed 0,1 (H05 komutu; kuyruk-ici referans kolu — once) +
                          <ad>-onucus  seed 0,1   3 ep, tam veri: A(a), H07, H08                                 (2+6)
         asama 3 TAM      <ad>         seed 0,1,2 20 ep: A(a), sonra H07, sonra H08 (ebeveynle ayni seed kumesi) (9)
  tur3b  asama 3 TAM      GUC UZATMASI: h05-cozunurluk-384 s3,s4 -> h01-la-kayip s3,s4 (varyant adlari korunur; tur2/
                          tur1 tam komutlarinin aynisi, yalniz --seed). tur3'ten bagimsiz, ayri baslatilir.          (4)
Meta: --hipotez; --ebeveyn = ayni seed/asamanin ebeveyn kosum id'si (H07/H08: tur2 H05; A(a): tur1 H01 — komut ebeveyni,
      tek degisken onbellek). Referans kolunda ve tur3b'de bos (s3,s4 ebeveyn kosumu henuz yok).

Kullanim (WS kokunden):
  python scripts/tur3_kuyruk_olustur.py --kok . --sk ../SK --veri-kok /content/isic34/data/isic2018 \
      --onbellek /content/isic34/data/onbellek_256 --onbellek-384 /content/isic34/data/onbellek_384 [--ad tur3b]
  (yerel; Git Bash'te MSYS_NO_PATHCONV=1 ve --sk ../tools)
Idempotent: dosya ayni satirlarla varsa dokunulmaz; farkliysa --zorla gerekir (kosulmus kuyrukta reddedilir).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# tur1/tur2 ile ayni canli erken durdurma kurallari (protokol esitligi)
KURAL = {
    1: {"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 900},
    2: {"nan_kes": True, "min_adim": 2, "alt_sinir": {"val_bacc": 0.20}, "sabit_sn": 600,
        "ilerleme_zorunlu_sn": 900},
    3: {"nan_kes": True, "min_adim": 3, "alt_sinir": {"val_bacc": 0.25}, "sabit_sn": 900,
        "ilerleme_zorunlu_sn": 900},
}
ASAMA_EK = {1: ["--epoch", "2", "--max-ornek", "700", "--max-val", "350"], 2: ["--epoch", "3"], 3: ["--epoch", "20"]}
SON_EK = {1: "-duman", 2: "-onucus", 3: ""}
SEEDLER = {1: ["0"], 2: ["0", "1"], 3: ["0", "1", "2"]}
GUC_SEEDLER = ["3", "4"]
# Zaman siniri (dk). 224 px kollar tur1 degerleri; 384 px kollar tur2 H05 degerleri (duman 116 s, on-ucus ~550 s,
# tam ~2880 s olculdu); H08 on-ucus karti egitim_sure_sn ust 3500 s -> 65 dk.
ZAMAN_224 = {1: 15, 2: 25, 3: 60}
ZAMAN_384 = {1: 30, 2: 55, 3: 100}
ZAMAN_H08 = {1: 30, 2: 65, 3: 100}

# Ebeveyn kosum id'leri
EBEVEYN_H05 = {  # tur2 (hipotezler/H07.md, H08.md "Ebeveyn varyant"; sonuclar/leaderboard.md)
    1: {"0": "20261202-153931_h05-cozunurluk-384-duman_s0"},
    2: {"0": "20261202-155908_h05-cozunurluk-384-onucus_s0", "1": "20261202-160821_h05-cozunurluk-384-onucus_s1"},
    3: {"0": "20261202-174254_h05-cozunurluk-384_s0", "1": "20261202-183059_h05-cozunurluk-384_s1",
        "2": "20261202-191806_h05-cozunurluk-384_s2"},
}
EBEVEYN_H01 = {  # tur1 (A(a) komut ebeveyni)
    1: {"0": "20261202-111828_h01-la-kayip-duman_s0"},
    2: {"0": "20261202-113008_h01-la-kayip-onucus_s0", "1": "20261202-113349_h01-la-kayip-onucus_s1"},
    3: {"0": "20261202-115232_h01-la-kayip_s0", "1": "20261202-121201_h01-la-kayip_s1",
        "2": "20261202-123126_h01-la-kayip_s2"},
}
H01_BETIK = "varyantlar/h01-la-kayip/kos.py"
H05_BETIK = "varyantlar/h05-cozunurluk-384/kos.py"
H01_ARG = ["--loss", "la_tau1"]
REF_AD = "ebeveyn-h05-onucus"
REF_ETIKET = ("ebeveyn referans kolu: H05 komutu (varyantlar/h05-cozunurluk-384/kos.py --loss la_tau1 --img 384, onbellek_384), "
              "asama 2; tur3 asama-2 beklenti kapisi (yon_vs/tavan/sure_orani/kollar_farkli) icin ayni oturumda yeniden olcum")
ABL = "h05-abl-a-onbellek384-img224"
VARYANTLAR = {  # ad: (hipotez, kosucu, kartin argumani, etiket, onbellek, ebeveyn tablosu, zaman)
    ABL: ("H05", "varyantlar/h05-abl-a-onbellek384-img224/kos.py", ["--img", "224"],
          "ABLASYON (a) H05 onbellek-kontrol kolu (KART DEGIL, karar yok): H01 la_tau1 + onbellek_384 + --img 224",
          "384", EBEVEYN_H01, ZAMAN_224),
    "h07-cosine-lr": ("H07", "varyantlar/h07-cosine-lr/kos.py", ["--img", "384", "--zamanlayici", "cosine"],
                      "H07 lr cizelgesi sabit -> cosine (isinmasiz, lr_min 1e-6), ebeveyn H05 384 px", "384",
                      EBEVEYN_H05, ZAMAN_384),
    "h08-geometrik-ra": ("H08", "varyantlar/h08-geometrik-ra/kos.py", ["--img", "384", "--aug", "geo_randaug_m9"],
                         "H08 yalniz-geometrik RandAugment m9 (Rotate/ShearX/ShearY/TranslateX/YRel; CJ 0.2 korunur), "
                         "ebeveyn H05 384 px", "384", EBEVEYN_H05, ZAMAN_H08),
}
GUC = {  # tur3b: varyant adi korunur (leaderboard n=5)
    "h05-cozunurluk-384": ("H05", H05_BETIK, ["--img", "384"],
                           "GUC UZATMASI tur3 (karar degil): H05 384 px seed 3,4 (tur2 komutu aynen)", "384", ZAMAN_384),
    "h01-la-kayip": ("H01", H01_BETIK, [],
                     "GUC UZATMASI tur3 (karar degil): H01 la_tau1 seed 3,4 (tur1 komutu aynen)", "256", ZAMAN_224),
}
PLANLAR = {
    "tur3": [(1, [ABL, "h07-cosine-lr", "h08-geometrik-ra"]),
             (2, [REF_AD, ABL, "h07-cosine-lr", "h08-geometrik-ra"]),
             (3, [ABL, "h07-cosine-lr", "h08-geometrik-ra"])],
    "tur3b": [(3, ["h05-cozunurluk-384", "h01-la-kayip"])],
}


def komut(a, betik, asama, seed, onbellek, ek):
    k = [a.python, betik, "--veri-kok", a.veri_kok, "--splits", "data/splits",
         "--run-dir", "{RUN_DIR}", "--seed", seed, "--asama", str(asama)] + ASAMA_EK[asama]
    if onbellek:
        k += ["--onbellek", onbellek]
    return k + ["--cihaz", "cuda", "--workers", str(a.workers)] + H01_ARG + ek


def satirlar(a, plan_adi=None):
    plan_adi = plan_adi or a.plan or a.ad
    if plan_adi not in PLANLAR:
        raise SystemExit(f"HATA: bilinmeyen plan '{plan_adi}' (secenekler: {sorted(PLANLAR)}; --plan ile ver)")
    out = []
    for asama, adlar in PLANLAR[plan_adi]:
        for ad in adlar:
            if plan_adi == "tur3b":
                hip, betik, ek, etiket, obk, zaman = GUC[ad]
                for s in GUC_SEEDLER:
                    ob = a.onbellek_384 if obk == "384" else a.onbellek
                    out.append({"varyant": ad, "seed": s, "etiket": etiket, "hipotez": hip, "ebeveyn": None,
                                "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(zaman[asama]),
                                "kural": json.dumps(KURAL[asama]), "komut": komut(a, betik, asama, s, ob, ek)})
                continue
            for s in SEEDLER[asama]:
                if ad == REF_AD:
                    hip, ebeveyn, betik, ek, etiket, ob, zdk = (None, None, H05_BETIK, ["--img", "384"], REF_ETIKET,
                                                                 a.onbellek_384, ZAMAN_384[asama])
                    varyant = REF_AD
                else:
                    hip, betik, ek, etiket, obk, eb, zaman = VARYANTLAR[ad]
                    ob = a.onbellek_384 if obk == "384" else a.onbellek
                    ebeveyn = eb[asama][s]
                    zdk = zaman[asama]
                    varyant = ad + SON_EK[asama]
                out.append({"varyant": varyant, "seed": s, "etiket": etiket, "hipotez": hip, "ebeveyn": ebeveyn,
                            "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(zdk),
                            "kural": json.dumps(KURAL[asama]), "komut": komut(a, betik, asama, s, ob, ek)})
    return out


def arguman(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".", help="WS koku")
    p.add_argument("--sk", default=None, help="SK betik klasoru (kuyruk.py burada); --yalniz-yazdir'da gerekmez")
    p.add_argument("--ad", default="tur3", help="kuyruk adi (plan adi da varsayilan olarak budur)")
    p.add_argument("--plan", default=None, choices=sorted(PLANLAR), help="plan (varsayilan: --ad)")
    p.add_argument("--veri-kok", required=True, help="acilmis isic2018 koku (mutlak yol onerilir)")
    p.add_argument("--onbellek", required=True, help="onbellek_256 (yalniz tur3b H01)")
    p.add_argument("--onbellek-384", required=True, help="onbellek_384 (tur3 butun kollar, tur3b H05)")
    p.add_argument("--python", default="python", help="kosum komutundaki yorumlayici")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--zorla", action="store_true")
    p.add_argument("--yalniz-yazdir", action="store_true", help="dosya yazmadan satirlari JSON olarak bas")
    return p.parse_args(argv)


def main():
    a = arguman()
    kok = Path(a.kok).resolve()
    hedef = satirlar(a)
    if a.yalniz_yazdir:
        for j in hedef:
            print(json.dumps(j, ensure_ascii=False))
        return 0
    if not a.sk:
        raise SystemExit("HATA: --sk gerekli")
    kuyruk_py = Path(a.sk).resolve() / "kuyruk.py"
    if not kuyruk_py.exists():
        raise SystemExit(f"HATA: {kuyruk_py} yok")
    for b in {H01_BETIK, H05_BETIK} | {v[1] for v in VARYANTLAR.values()}:
        if not (kok / b).exists():
            raise SystemExit(f"HATA: kosucu yok: {kok / b}")
    jsonl = kok / "kuyruk" / f"{a.ad}.jsonl"
    bek = kok / "kuyruk" / f"{a.ad}.beklenti.json"
    if not bek.exists():
        raise SystemExit(f"HATA: {bek} yok — on-kayitli beklenti kuyruktan ONCE yazilir (M8/K6).")
    if jsonl.exists():
        mevcut = [json.loads(s) for s in jsonl.read_text(encoding="utf-8").splitlines()
                  if s.strip() and not s.startswith("#")]
        if mevcut == hedef:
            print(f"[tur3-kuyruk] {jsonl} zaten ayni {len(hedef)} satiri iceriyor — dokunulmadi.")
            return 0
        kosulmus = (kok / "runs" / "kuyruklar" / f"{a.ad}.KUYRUK.done").exists() or \
                   (kok / "runs" / "kuyruklar" / f"{a.ad}.baslat.json").exists()
        if kosulmus:
            raise SystemExit(f"HATA: '{a.ad}' kuyrugu kosulmus/baslatilmis; satirlar degistirilemez. "
                             f"Yeni ad ver (--ad {a.ad}-v2 --plan {a.plan or a.ad}).")
        if not a.zorla:
            raise SystemExit(f"HATA: {jsonl} farkli satirlarla var (ornegin baska makinenin yollari). "
                             f"Yeniden uretmek icin --zorla.")
        jsonl.unlink()
    for j in hedef:
        cmd = [sys.executable, str(kuyruk_py), "--kok", str(kok), "ekle", a.ad, "--varyant", j["varyant"],
               "--seed", j["seed"], "--etiket", j["etiket"], "--asama", str(j["asama"]),
               "--zaman-siniri-dk", str(j["zaman_siniri_dk"]), "--kural", j["kural"]]
        if j["hipotez"]:
            cmd += ["--hipotez", j["hipotez"]]
        if j["ebeveyn"]:
            cmd += ["--ebeveyn", j["ebeveyn"]]
        if j["gpu_zorunlu"]:
            cmd.append("--gpu-zorunlu")
        cmd += ["--"] + j["komut"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"HATA: kuyruk.py ekle: {r.stderr or r.stdout}")
        print(r.stdout.strip())
    mevcut = [json.loads(s) for s in jsonl.read_text(encoding="utf-8").splitlines() if s.strip()]
    if mevcut != hedef:
        raise SystemExit("HATA: yazilan kuyruk beklenen satirlarla uyusmuyor (kuyruk.py ekle bicimi degismis?)")
    say = {k: sum(1 for j in hedef if j["asama"] == k) for k in (1, 2, 3)}
    print(f"[tur3-kuyruk] {jsonl}: {len(hedef)} kosum (asama 1: {say[1]}, asama 2: {say[2]}, asama 3: {say[3]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
