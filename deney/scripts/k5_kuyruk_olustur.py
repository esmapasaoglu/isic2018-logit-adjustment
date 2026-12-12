#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_kuyruk_olustur.py — K5 ablasyon kuyrugu `k5a` (val; test'ten ONCE) — SK/kuyruk.py `ekle` arayuzuyle. tur4_kuyruk_olustur.py
MODUL olarak kullanilir (komut(), satir(), KURAL, ASAMA_EK, SON_EK, Z224, EB_K, REF_K, H09 — kopya yok).

Kollar (sef K5 karari 2026-12-03; sonuclar/k5-protokol.md):
  H09@K      h09-metadata-fuzyon         tur4a/tur4b'deki H09 satirlari BIREBIR (T4.satir(H09, ...)) — K komutu + kosucu h09
  B384-meta  baseline-onbellek384-meta   B384 satiri (tur4y) + kosucu varyantlar/baseline-onbellek384-meta/kos.py + '--loss ce
                                         --img 224' (rakip varsayilanlari, acikca) — tek fark metadata dali
  ref        ebeveyn-k-onucus            T4 REF_K satiri aynen (K komutu, asama 2, s0,s1)
  ref        ebeveyn-b384-onucus         B384 komutu aynen, asama 2 (B384'un tur4y'de on-ucusu yoktu -> kuyruk-ici referans)
Planlar (beklenti kuyruk/<ad>.beklenti.json kuyruktan ONCE yazilmis olmali; M8/K6):
  k5a     asama 1 DUMAN   B384-meta, H09@K (s0)                                                      (2)
          asama 2 ON-UCUS ebeveyn-b384-onucus s0,s1, ebeveyn-k-onucus s0,s1 (once) + B384-meta, H09@K s0,s1   (8)
          asama 3 TAM     B384-meta s0,s1,s2 -> H09@K s0,s1,s2                                        (6)
  k5a-v2  asama 3 TAM     ayni 6 satir (k5a asama-1/2 kapisinda durur ve sef teshisle devam karari verirse; tek asama)
Ebeveyn id'leri: H09@K -> K kosumlari (T4.EB_K); B384-meta -> B384 kosumlari (duman tur4y; tam s0-s2); on-ucusta B384 eslesigi yok.

Kullanim (WS kokunden):
  python scripts/k5_kuyruk_olustur.py --kok . --sk ../SK --ad k5a --veri-kok /content/isic34/data/isic2018 \
      --onbellek-384 /content/isic34/data/onbellek_384
  (yerel; Git Bash'te MSYS_NO_PATHCONV=1 ve --sk ../tools)
Idempotent: ayni satirlar varsa dokunulmaz; farkliysa --zorla (kosulmus kuyrukta reddedilir).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]


def modul_yukle(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


T4 = modul_yukle("tur4_kuyruk_olustur_mod", WS / "scripts" / "tur4_kuyruk_olustur.py")

H09, REF_K, B384 = T4.H09, T4.REF_K, T4.B384
B384M = "baseline-onbellek384-meta"
REF_B384 = "ebeveyn-b384-onucus"
B384M_BETIK = "varyantlar/baseline-onbellek384-meta/kos.py"
B384M_ARG = ["--loss", "ce", "--img", "224"]
EB_B384 = {1: {"0": "20261203-063503_baseline-onbellek384-duman_s0"},
           3: {"0": "20261203-080234_baseline-onbellek384_s0", "1": "20261203-082524_baseline-onbellek384_s1",
               "2": "20261203-084813_baseline-onbellek384_s2"}}
YENI = {  # kol: (hipotez, kosucu, ek argumanlar, etiket, ebeveyn tablosu, zaman)
    B384M: (None, B384M_BETIK, B384M_ARG,
            "K5 ABLASYON / ADALET (M3; H09 Ablasyon (a); KART DEGIL): B384 (rakip duz CE + onbellek_384) + H09 metadata dali; "
            "k5-protokol P2 referansi", EB_B384, T4.Z224),
    REF_B384: (None, T4.RAKIP_BETIK, [],
               "ebeveyn referans kolu: B384 komutu (scripts/rakip_kos.py, onbellek_384) aynen, asama 2; k5a asama-2 kapisi "
               "(B384-meta yon_vs/tavan) icin ayni oturumda olcum", None, T4.Z224),
}
S3 = ["0", "1", "2"]
PLANLAR = {
    "k5a": [(1, [(B384M, ["0"]), (H09, ["0"])]),
            (2, [(REF_B384, ["0", "1"]), (REF_K, ["0", "1"]), (B384M, ["0", "1"]), (H09, ["0", "1"])]),
            (3, [(B384M, S3), (H09, S3)])],
    "k5a-v2": [(3, [(B384M, S3), (H09, S3)])],
}


def satir(a, kol, asama, s):
    if kol in T4.KOLLAR:  # H09, REF_K: tur4 tanimi BIREBIR
        return T4.satir(a, kol, asama, s)
    hip, betik, ek, etiket, eb, zaman = YENI[kol]
    varyant = kol if kol == REF_B384 else kol + T4.SON_EK[asama]
    return {"varyant": varyant, "seed": s, "etiket": etiket, "hipotez": hip,
            "ebeveyn": (eb or {}).get(asama, {}).get(s), "gpu_zorunlu": True, "asama": asama,
            "zaman_siniri_dk": float(zaman[asama]), "kural": json.dumps(T4.KURAL[asama]),
            "komut": T4.komut(a, betik, asama, s, False, ek)}


def satirlar(a, plan_adi=None):
    plan_adi = plan_adi or a.plan or a.ad
    if plan_adi not in PLANLAR:
        raise SystemExit(f"HATA: bilinmeyen plan '{plan_adi}' (secenekler {sorted(PLANLAR)})")
    return [satir(a, kol, asama, s) for asama, liste in PLANLAR[plan_adi] for kol, ss in liste for s in ss]


def arguman(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".")
    p.add_argument("--sk", default=None)
    p.add_argument("--ad", default="k5a")
    p.add_argument("--plan", default=None, choices=sorted(PLANLAR))
    p.add_argument("--veri-kok", required=True)
    p.add_argument("--onbellek-384", required=True)
    p.add_argument("--python", default="python")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--zorla", action="store_true")
    p.add_argument("--yalniz-yazdir", action="store_true")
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
    for b in {j["komut"][1] for j in hedef}:
        if not (kok / b).exists():
            raise SystemExit(f"HATA: kosucu yok: {kok / b}")
    jsonl, bek = kok / "kuyruk" / f"{a.ad}.jsonl", kok / "kuyruk" / f"{a.ad}.beklenti.json"
    if not bek.exists():
        raise SystemExit(f"HATA: {bek} yok — on-kayitli beklenti kuyruktan ONCE yazilir (M8/K6).")
    if jsonl.exists():
        mevcut = [json.loads(s) for s in jsonl.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]
        if mevcut == hedef:
            print(f"[k5-kuyruk] {jsonl} zaten ayni {len(hedef)} satiri iceriyor — dokunulmadi.")
            return 0
        if (kok / "runs" / "kuyruklar" / f"{a.ad}.baslat.json").exists():
            raise SystemExit(f"HATA: '{a.ad}' baslatilmis; satirlar degistirilemez (yeni ad: --ad {a.ad}-v2 --plan ...)")
        if not a.zorla:
            raise SystemExit(f"HATA: {jsonl} farkli satirlarla var (baska makinenin yollari?). Yeniden uretmek icin --zorla.")
        jsonl.unlink()
    for j in hedef:
        cmd = [sys.executable, str(kuyruk_py), "--kok", str(kok), "ekle", a.ad, "--varyant", j["varyant"], "--seed", j["seed"],
               "--etiket", j["etiket"], "--asama", str(j["asama"]), "--zaman-siniri-dk", str(j["zaman_siniri_dk"]),
               "--kural", j["kural"]]
        if j["hipotez"]:
            cmd += ["--hipotez", j["hipotez"]]
        if j["ebeveyn"]:
            cmd += ["--ebeveyn", j["ebeveyn"]]
        if j["gpu_zorunlu"]:
            cmd.append("--gpu-zorunlu")
        r = subprocess.run(cmd + ["--"] + j["komut"], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"HATA: kuyruk.py ekle: {r.stderr or r.stdout}")
    mevcut = [json.loads(s) for s in jsonl.read_text(encoding="utf-8").splitlines() if s.strip()]
    if mevcut != hedef:
        raise SystemExit("HATA: yazilan kuyruk beklenen satirlarla uyusmuyor")
    say = {k: sum(1 for j in hedef if j["asama"] == k) for k in (1, 2, 3)}
    print(f"[k5-kuyruk] {jsonl}: {len(hedef)} kosum (asama 1: {say[1]}, asama 2: {say[2]}, asama 3: {say[3]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
