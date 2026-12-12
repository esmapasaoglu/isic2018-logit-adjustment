#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k3_kuyruk_olustur.py — K3 baseline kademeli kuyrugunu (kuyruk/k3-baseline.jsonl) SK/kuyruk.py `ekle`
arayuzuyle uretir. Yollar makineye gore arguman olarak verilir; komutlar WS-goreli
(kosum.py komutu cwd=WS ile kosar), bu yuzden ayni dosya yerelde ve Colab'da gecerlidir —
yalniz --veri-kok / --onbellek mutlak yollari makineye ozeldir.

Asamalar (kosum-izleme.md K6; beklenti: kuyruk/k3-baseline.beklenti.json, kosumdan ONCE yazildi):
  1 DUMAN    varyant baseline-duman   seed 0       2 epoch, 700 train / 350 val alt kumesi
  2 ON-UCUS  varyant baseline-onucus  seed 0,1     3 epoch, tam veri (tam kod yolu, kisaltilmis)
  3 TAM      varyant baseline         seed 0,1,2   20 epoch, tam veri (Karabiyik 2026 Tab.4 protokolu)
Duman/on-ucus varyant adlari bilincli olarak 'baseline' DEGIL: replikasyon_kapisi.py ve leaderboard.py
asamaya gore suzmez; kisaltilmis kosumlar baseline ortalamasina karismasin.

Kullanim (WS kokunden):
  # Colab
  python scripts/k3_kuyruk_olustur.py --kok . --sk ../SK --veri-kok /content/isic34/data/isic2018 \
      --onbellek /content/isic34/data/onbellek_256
  # yerel (yalniz dosyayi uretmek/denetlemek icin; GPU yok)
  python scripts/k3_kuyruk_olustur.py --kok . --sk ../tools \
      --veri-kok /content/isic34/data/isic2018 --onbellek /content/isic34/data/onbellek_256
Idempotent: dosya ayni satirlarla varsa dokunulmaz; farkliysa --zorla gerekir (kosulmus kuyrukta
--zorla da reddedilir: yeni ad ver, ornegin --ad k3-baseline-v2).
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

ETIKET = "timm 1.0.31 efficientnet_b0.ra_in1k duz CE, Karabiyik 2026 Tab.4 protokolu"
KURAL = {
    1: {"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 900},
    2: {"nan_kes": True, "min_adim": 2, "alt_sinir": {"val_bacc": 0.20}, "sabit_sn": 600,
        "ilerleme_zorunlu_sn": 900},
    3: {"nan_kes": True, "min_adim": 3, "alt_sinir": {"val_bacc": 0.25}, "sabit_sn": 900,
        "ilerleme_zorunlu_sn": 900},
}
ZAMAN_DK = {1: 15, 2: 25, 3: 60}


def satirlar(a):
    plan = [(1, "baseline-duman", 0, ["--epoch", "2", "--max-ornek", "700", "--max-val", "350"]),
            (2, "baseline-onucus", 0, ["--epoch", "3"]),
            (2, "baseline-onucus", 1, ["--epoch", "3"]),
            (3, "baseline", 0, ["--epoch", "20"]),
            (3, "baseline", 1, ["--epoch", "20"]),
            (3, "baseline", 2, ["--epoch", "20"])]
    out = []
    for asama, varyant, seed, ek in plan:
        komut = [a.python, "scripts/rakip_kos.py", "--veri-kok", a.veri_kok, "--splits", "data/splits",
                 "--run-dir", "{RUN_DIR}", "--seed", str(seed), "--asama", str(asama)] + ek
        if a.onbellek:
            komut += ["--onbellek", a.onbellek]
        komut += ["--cihaz", "cuda", "--workers", str(a.workers)]
        out.append({"varyant": varyant, "seed": str(seed), "etiket": ETIKET, "hipotez": None, "ebeveyn": None,
                    "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(ZAMAN_DK[asama]),
                    "kural": json.dumps(KURAL[asama]), "komut": komut})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".", help="WS koku")
    p.add_argument("--sk", required=True, help="SK betik klasoru (kuyruk.py burada)")
    p.add_argument("--ad", default="k3-baseline")
    p.add_argument("--veri-kok", required=True, help="acilmis isic2018 koku (mutlak yol onerilir)")
    p.add_argument("--onbellek", default=None, help="onbellek_olustur.py ciktisi (onerilir; 2 CPU)")
    p.add_argument("--python", default="python", help="kosum komutundaki yorumlayici")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--zorla", action="store_true")
    a = p.parse_args()

    kok = Path(a.kok).resolve()
    kuyruk_py = Path(a.sk).resolve() / "kuyruk.py"
    if not kuyruk_py.exists():
        raise SystemExit(f"HATA: {kuyruk_py} yok")
    jsonl = kok / "kuyruk" / f"{a.ad}.jsonl"
    bek = kok / "kuyruk" / f"{a.ad}.beklenti.json"
    if not bek.exists():
        print(f"UYARI: {bek} yok — kademeli kosum bu dosya olmadan baslamaz (on-kayit).")
    hedef = satirlar(a)
    if jsonl.exists():
        mevcut = [json.loads(s) for s in jsonl.read_text(encoding="utf-8").splitlines()
                  if s.strip() and not s.startswith("#")]
        if mevcut == hedef:
            print(f"[k3-kuyruk] {jsonl} zaten ayni {len(hedef)} satiri iceriyor — dokunulmadi.")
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
    print(f"[k3-kuyruk] {jsonl}: {len(hedef)} kosum (asama 1: 1, asama 2: 2, asama 3: 3)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
