#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur2_kuyruk_olustur.py — K4 tur 2 (H04/H05/H06; ebeveyn H01 `h01-la-kayip`) kademeli kuyruklarini SK/kuyruk.py
`ekle` arayuzuyle uretir (tur1_kuyruk_olustur.py ile ayni duzen). Komutlar WS-goreli (kosum.py cwd=WS ile kosar);
yalniz --veri-kok / --onbellek / --onbellek-384 mutlak yollari makineye ozeldir.

Her satir ebeveynin (tur1 `h01-la-kayip`) komutuyla BIREBIR ayni argumanlari tasir (kuyruk/tur1.jsonl'deki H01
satirlari; scripts/tur2_birim_kontrol.py K5 bunu satir satir denetler); tek fark varyant kosucusu
(varyantlar/<ad>/kos.py) + kartin argumani:
   H04 h04-randaugment     --aug randaug_m9
   H05 h05-cozunurluk-384  --img 384  (+ --onbellek degeri onbellek_384 — kartin "degisen tek sey"inin parcasi)
   H06 h06-renk-sog        --aug standart_sog

Planlar (beklenti dosyasi kuyruk/<ad>.beklenti.json kuyruktan ONCE yazilmis olmali; M8/K6):
  tur2   asama 1 DUMAN    <ad>-duman   seed 0     2 ep, 700/350 alt kume: H04, H05 (GPU bellek denetimi), H06   (3)
         asama 2 ON-UCUS  ebeveyn-h01-onucus seed 0,1 (H01 komutu; kuyruk-ici referans kolu — once) +
                          <ad>-onucus  seed 0,1   3 ep, tam veri: H04, H05, H06                                 (2+6)
         asama 3 TAM      <ad>         seed 0,1,2 20 ep: H04, sonra H05 (ebeveynle ayni seed kumesi)             (6)
  tur2b  asama 3 TAM      h06-renk-sog seed 0,1,2 — KOSULLU kart H06 (SIRALAMA tur 2 butce kapisi: tur-2 kumulatif
                          <= 8.5 GPU-saat; UZAT [H01+varyant s3,s4] H06'dan onceliklidir). Kuyruk yapisi kosullu
                          satir desteklemedigi icin ayri kuyruk; SEF karar verip ayrica baslatir.          (3)
Meta: --hipotez H0X, --ebeveyn = ayni seed/asamanin tur1 H01 kosum id'si (referans kolunda bos; tur1 ile ayni).

Kullanim (WS kokunden):
  python scripts/tur2_kuyruk_olustur.py --kok . --sk ../SK --veri-kok /content/isic34/data/isic2018 \
      --onbellek /content/isic34/data/onbellek_256 --onbellek-384 /content/isic34/data/onbellek_384 [--ad tur2b]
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

# tur1_kuyruk_olustur.py / k3 ile ayni canli erken durdurma kurallari (protokol esitligi)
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
# Zaman siniri (dk): tur1 degerleri (15/25/60); H05 icin kart butcesi ve ikincil_aralik egitim_sure_sn ust siniri
# (duman 1800 s, on-ucus 3000 s, tam 5400 s) + pay.
ZAMAN_DK = {1: 15, 2: 25, 3: 60}
ZAMAN_DK_H05 = {1: 30, 2: 55, 3: 100}

# Ebeveyn H01 kosum id'leri (kuyruk tur1; hipotez kartlari "Ebeveyn varyant", sonuclar/leaderboard.md)
EBEVEYN = {
    1: {"0": "20261202-111828_h01-la-kayip-duman_s0"},
    2: {"0": "20261202-113008_h01-la-kayip-onucus_s0", "1": "20261202-113349_h01-la-kayip-onucus_s1"},
    3: {"0": "20261202-115232_h01-la-kayip_s0", "1": "20261202-121201_h01-la-kayip_s1",
        "2": "20261202-123126_h01-la-kayip_s2"},
}
H01_BETIK = "varyantlar/h01-la-kayip/kos.py"
H01_ARG = ["--loss", "la_tau1"]
REF_AD = "ebeveyn-h01-onucus"
REF_ETIKET = ("ebeveyn referans kolu: H01 la_tau1 komutu (varyantlar/h01-la-kayip/kos.py --loss la_tau1), asama 2; "
              "tur2 asama-2 beklenti kapisi (yon_vs/tavan/sure_orani/kollar_farkli) icin ayni oturumda yeniden olcum")
VARYANTLAR = {  # ad: (hipotez, kosucu, kartin argumani, etiket, onbellek)
    "h04-randaugment": ("H04", "varyantlar/h04-randaugment/kos.py", ["--aug", "randaug_m9"],
                        "H04 RandAugment rand-m9-mstd0.5-inc1 + force_color_jitter (CJ 0.2 korunur), ebeveyn H01 la_tau1",
                        "256"),
    "h05-cozunurluk-384": ("H05", "varyantlar/h05-cozunurluk-384/kos.py", ["--img", "384"],
                           "H05 girdi cozunurlugu 224->384 px (onbellek kisa kenar 256->384), ebeveyn H01 la_tau1",
                           "384"),
    "h06-renk-sog": ("H06", "varyantlar/h06-renk-sog/kos.py", ["--aug", "standart_sog"],
                     "H06 Shades of Gray p=6 (train+eval basinda, goruntu-basina), ebeveyn H01 la_tau1", "256"),
}
PLANLAR = {
    "tur2": [(1, ["h04-randaugment", "h05-cozunurluk-384", "h06-renk-sog"]),
             (2, [REF_AD, "h04-randaugment", "h05-cozunurluk-384", "h06-renk-sog"]),
             (3, ["h04-randaugment", "h05-cozunurluk-384"])],
    "tur2b": [(3, ["h06-renk-sog"])],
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
            for s in SEEDLER[asama]:
                if ad == REF_AD:
                    hip, ebeveyn, betik, ek, etiket, ob, zdk = (None, None, H01_BETIK, [], REF_ETIKET, a.onbellek,
                                                                 ZAMAN_DK[asama])
                    varyant = REF_AD
                else:
                    hip, betik, ek, etiket, obk = VARYANTLAR[ad]
                    ob = a.onbellek_384 if obk == "384" else a.onbellek
                    ebeveyn = EBEVEYN[asama][s]
                    zdk = (ZAMAN_DK_H05 if ad == "h05-cozunurluk-384" else ZAMAN_DK)[asama]
                    varyant = ad + SON_EK[asama]
                out.append({"varyant": varyant, "seed": s, "etiket": etiket, "hipotez": hip, "ebeveyn": ebeveyn,
                            "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(zdk),
                            "kural": json.dumps(KURAL[asama]), "komut": komut(a, betik, asama, s, ob, ek)})
    return out


def arguman(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".", help="WS koku")
    p.add_argument("--sk", default=None, help="SK betik klasoru (kuyruk.py burada); --yalniz-yazdir'da gerekmez")
    p.add_argument("--ad", default="tur2", help="kuyruk adi (plan adi da varsayilan olarak budur)")
    p.add_argument("--plan", default=None, choices=sorted(PLANLAR), help="plan (varsayilan: --ad)")
    p.add_argument("--veri-kok", required=True, help="acilmis isic2018 koku (mutlak yol onerilir)")
    p.add_argument("--onbellek", required=True, help="onbellek_256 (ebeveyn, H04, H06, referans kolu)")
    p.add_argument("--onbellek-384", required=True, help="onbellek_384 (yalniz H05)")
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
    for b in {H01_BETIK} | {v[1] for v in VARYANTLAR.values()}:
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
            print(f"[tur2-kuyruk] {jsonl} zaten ayni {len(hedef)} satiri iceriyor — dokunulmadi.")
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
    print(f"[tur2-kuyruk] {jsonl}: {len(hedef)} kosum (asama 1: {say[1]}, asama 2: {say[2]}, asama 3: {say[3]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
