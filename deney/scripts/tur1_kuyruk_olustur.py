#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur1_kuyruk_olustur.py — K4 tur 1 (H01/H02/H03) kademeli kuyrugunu (kuyruk/tur1.jsonl) SK/kuyruk.py `ekle`
arayuzuyle uretir (k3_kuyruk_olustur.py ile ayni duzen). Komutlar WS-goreli (kosum.py cwd=WS ile kosar);
yalniz --veri-kok / --onbellek mutlak yollari makineye ozeldir.

Her satir ebeveynin (k3 `baseline`) komutuyla BIREBIR ayni argumanlari tasir; tek fark varyant kosucusu
(varyantlar/<ad>/kos.py) + kartin tek argumani (--loss la_tau1 | --loss ce_tersfrekans | --sampler sinif_dengeli).

Asamalar (kosum-izleme.md K6; beklenti: kuyruk/tur1.beklenti.json, kuyruktan ONCE yazildi):
  1 DUMAN    <ad>-duman    seed 0      2 epoch, 700 train / 350 val alt kumesi        (3 kosum)
  2 ON-UCUS  baseline-onucus seed 0,1 (ebeveyn referans kolu; beklenti_kontrol kuyruk-ici referans ister)
             <ad>-onucus   seed 0,1    3 epoch, tam veri                               (2 + 6 kosum)
  3 TAM      <ad>          seed 0,1,2  20 epoch, tam veri (ebeveynle ayni seed kumesi)  (9 kosum)
Sira: asama icinde H01, H02, H03. Meta: --hipotez H0X, --ebeveyn = ayni seed'in k3 ebeveyn kosum id'si.

Kullanim (WS kokunden):
  # Colab
  python scripts/tur1_kuyruk_olustur.py --kok . --sk ../SK --veri-kok /content/isic34/data/isic2018 \
      --onbellek /content/isic34/data/onbellek_256
  # yerel (yalniz dosyayi uretmek/denetlemek icin; Git Bash'te MSYS_NO_PATHCONV=1)
  python scripts/tur1_kuyruk_olustur.py --kok . --sk ../tools \
      --veri-kok /content/isic34/data/isic2018 --onbellek /content/isic34/data/onbellek_256
Idempotent: dosya ayni satirlarla varsa dokunulmaz; farkliysa --zorla gerekir (kosulmus kuyrukta --zorla da
reddedilir: yeni ad ver, ornegin --ad tur1-v2).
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

# k3_kuyruk_olustur.py ile ayni canli erken durdurma kurallari ve zaman sinirlari (protokol esitligi)
KURAL = {
    1: {"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 900},
    2: {"nan_kes": True, "min_adim": 2, "alt_sinir": {"val_bacc": 0.20}, "sabit_sn": 600,
        "ilerleme_zorunlu_sn": 900},
    3: {"nan_kes": True, "min_adim": 3, "alt_sinir": {"val_bacc": 0.25}, "sabit_sn": 900,
        "ilerleme_zorunlu_sn": 900},
}
ZAMAN_DK = {1: 15, 2: 25, 3: 60}
ASAMA_EK = {1: ["--epoch", "2", "--max-ornek", "700", "--max-val", "350"], 2: ["--epoch", "3"], 3: ["--epoch", "20"]}

# ebeveyn kosum id'leri (k3-baseline kuyrugu; sonuclar/leaderboard.md, hipotez kartlari "Ebeveyn varyant")
EBEVEYN = {
    1: {"0": "20261201-132826_baseline-duman_s0"},
    2: {"0": "20261201-132950_baseline-onucus_s0", "1": "20261201-133332_baseline-onucus_s1"},
    3: {"0": "20261201-133702_baseline_s0", "1": "20261201-135513_baseline_s1", "2": "20261201-141326_baseline_s2"},
}
VARYANTLAR = [  # (hipotez, varyant adi, kosucu, kartin tek argumani, etiket)
    ("H01", "h01-la-kayip", "varyantlar/h01-la-kayip/kos.py", ["--loss", "la_tau1"],
     "H01 LA-kayip: CE(z + log pi, y), tau=1, pi=train.csv; cikarimda ham z (Menon 2021)"),
    ("H02", "h02-tersfrekans-ce", "varyantlar/h02-tersfrekans-ce/kos.py", ["--loss", "ce_tersfrekans"],
     "H02 ters-frekans CE: weight w_c=N/(K*n_c), k=1, train.csv (Gessert 2018)"),
    ("H03", "h03-dengeli-ornekleme", "varyantlar/h03-dengeli-ornekleme/kos.py", ["--sampler", "sinif_dengeli"],
     "H03 sinif-dengeli ornekleme: WeightedRandomSampler 1/n_c, num_samples=len(train), seed'li generator"),
]
REF_ETIKET = ("ebeveyn referans kolu: baseline protokolu (rakip_kos.py, varyant argumani yok); tur1 asama-2 "
              "beklenti kapisi icin ayni oturumda yeniden olcum")
SON_EK = {1: "-duman", 2: "-onucus", 3: ""}
SEEDLER = {1: ["0"], 2: ["0", "1"], 3: ["0", "1", "2"]}


def satirlar(a):
    plan = []  # (asama, varyant, seed, hipotez, ebeveyn, betik, varyant_arg, etiket)
    for asama in (1, 2, 3):
        if asama == 2:
            for s in SEEDLER[2]:
                plan.append((2, "baseline-onucus", s, None, None, "scripts/rakip_kos.py", [], REF_ETIKET))
        for hip, ad, betik, varg, etiket in VARYANTLAR:
            for s in SEEDLER[asama]:
                plan.append((asama, ad + SON_EK[asama], s, hip, EBEVEYN[asama][s], betik, varg, etiket))
    out = []
    for asama, varyant, seed, hip, ebeveyn, betik, varg, etiket in plan:
        komut = [a.python, betik, "--veri-kok", a.veri_kok, "--splits", "data/splits",
                 "--run-dir", "{RUN_DIR}", "--seed", seed, "--asama", str(asama)] + ASAMA_EK[asama]
        if a.onbellek:
            komut += ["--onbellek", a.onbellek]
        komut += ["--cihaz", "cuda", "--workers", str(a.workers)] + varg
        out.append({"varyant": varyant, "seed": seed, "etiket": etiket, "hipotez": hip, "ebeveyn": ebeveyn,
                    "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(ZAMAN_DK[asama]),
                    "kural": json.dumps(KURAL[asama]), "komut": komut})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".", help="WS koku")
    p.add_argument("--sk", required=True, help="SK betik klasoru (kuyruk.py burada)")
    p.add_argument("--ad", default="tur1")
    p.add_argument("--veri-kok", required=True, help="acilmis isic2018 koku (mutlak yol onerilir)")
    p.add_argument("--onbellek", default=None, help="onbellek_olustur.py ciktisi (ebeveynle ayni: onbellek_256)")
    p.add_argument("--python", default="python", help="kosum komutundaki yorumlayici")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--zorla", action="store_true")
    a = p.parse_args()

    kok = Path(a.kok).resolve()
    kuyruk_py = Path(a.sk).resolve() / "kuyruk.py"
    if not kuyruk_py.exists():
        raise SystemExit(f"HATA: {kuyruk_py} yok")
    for _, _, betik, _, _ in VARYANTLAR:
        if not (kok / betik).exists():
            raise SystemExit(f"HATA: varyant kosucusu yok: {kok / betik}")
    jsonl = kok / "kuyruk" / f"{a.ad}.jsonl"
    bek = kok / "kuyruk" / f"{a.ad}.beklenti.json"
    if not bek.exists():
        raise SystemExit(f"HATA: {bek} yok — on-kayitli beklenti kuyruktan ONCE yazilir (M8/K6).")
    hedef = satirlar(a)
    if jsonl.exists():
        mevcut = [json.loads(s) for s in jsonl.read_text(encoding="utf-8").splitlines()
                  if s.strip() and not s.startswith("#")]
        if mevcut == hedef:
            print(f"[tur1-kuyruk] {jsonl} zaten ayni {len(hedef)} satiri iceriyor — dokunulmadi.")
            return 0
        kosulmus = (kok / "runs" / "kuyruklar" / f"{a.ad}.KUYRUK.done").exists() or \
                   (kok / "runs" / "kuyruklar" / f"{a.ad}.baslat.json").exists()
        if kosulmus:
            raise SystemExit(f"HATA: '{a.ad}' kuyrugu kosulmus/baslatilmis; satirlar degistirilemez. "
                             f"Yeni ad ver (--ad {a.ad}-v2).")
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
    print(f"[tur1-kuyruk] {jsonl}: {len(hedef)} kosum (asama 1: {say[1]}, asama 2: {say[2]}, asama 3: {say[3]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
