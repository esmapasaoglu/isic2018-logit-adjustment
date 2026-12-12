#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur4_kuyruk_olustur.py — K4 tur 4 (ebeveyn K = `h05-abl-a-onbellek384-img224`; yedek H05) kuyruklarini SK/kuyruk.py `ekle`
arayuzuyle uretir (tur3_kuyruk_olustur.py ile ayni duzen). Komutlar WS-goreli (kosum.py cwd=WS); yalniz --veri-kok /
--onbellek-384 mutlak yollari makineye ozeldir.

Her satir ebeveyninin komutuyla BIREBIR ayni argumanlari tasir; tek fark kosucu + kartin argumani (tur4_birim_kontrol K4):
   K s3,s4   h05-abl-a-onbellek384-img224   tur3 K tam satiri, yalniz --seed (varyant adi korunur -> n=5)
   ref       ebeveyn-k-onucus               tur3 K on-ucus satiri AYNEN (asama 2, seed 0,1; kuyruk-ici referans)
   H09       h09-metadata-fuzyon            K komutu AYNEN, kosucu varyantlar/h09-metadata-fuzyon/kos.py
   H10       h10-rrc-olcek-0255             K komutu + --rrc-olcek 0.255,1.0
   H08b      h08b-geometrik-ra-224          K komutu + --aug geo_randaug_m9
   B384      baseline-onbellek384           k3-baseline satiri AYNEN, yalniz --onbellek onbellek_256 -> onbellek_384
   yedek:    ebeveyn-h05-onucus (tur3 ref satiri aynen), h09-metadata-fuzyon-384 (H05 komutu, kosucu h09)
Planlar (beklenti dosyasi kuyruk/<ad>.beklenti.json kuyruktan ONCE yazilmis olmali; M8/K6):
  tur4a     asama 1 DUMAN   H09, H10, H08b, B384 (s0)                                                    (4)
            asama 2 ON-UCUS ebeveyn-k-onucus s0,s1 (once) + H09, H10, H08b s0,s1                         (8)
            asama 3 TAM     K s3,s4 -> B384 s0,s1,s2                                                     (5)
  tur4a-v2  asama 3 TAM     K s3,s4 -> B384 s0-s2 (tur4a asama-1/2 kapisinda durursa; tek asamali)       (5)
  tur4b     asama 3 TAM     H09 s0-s2 -> H10 s0-s2 (tek asamali: on-ucus kapisi tur4a'da gecildi;
                            kapi (b) tur4a ile tur4b arasinda uygulanir)                                  (6)
  tur4b-h09 / tur4b-h10     yalniz bir kart (oteki on-ucus kapisinda OLDUyse)                            (3)
  tur4c / tur4d  asama 3    KOSULLU — `--kollar` ile sef secer, sira korunur: h09-uzat (H09 s3,s4), h10-uzat (H10 s3,s4),
                            h08b (H08b s0-s2), h08b-uzat (H08b s3,s4), b384-uzat (B384 s3,s4)
  tur4y     YEDEK MOD (kapi (a) tetiklenirse, tur4a YERINE): asama 1 H09-384, B384; asama 2 ebeveyn-h05-onucus
            s0,s1 + H09-384 s0,s1; asama 3 K s3,s4 (bilgi) -> B384 s0-s2 -> H09-384 s0-s2                 (2+4+8)
  tur4y-b   YEDEK MOD (kapi (b) tur4a'dan sonra tetiklenirse): H09-384 duman -> ref + H09-384 on-ucus -> H09-384 s0-s2
  tur4yc    YEDEK MOD kosullu: `--kollar` h09y-uzat (H09-384 s3,s4), b384-uzat
Meta: --hipotez; --ebeveyn = ayni seed/asamanin ebeveyn kosum id'si (kartlar: tur3 K kosumlari; B384: k3 baseline; K s3,s4 ve
      butun s3,s4 satirlarinda bos — tur3b emsali; eslestirme ikincil betikte seed ile).

Kullanim (WS kokunden):
  python scripts/tur4_kuyruk_olustur.py --kok . --sk ../SK --ad tur4a --veri-kok /content/isic34/data/isic2018 \
      --onbellek-384 /content/isic34/data/onbellek_384
  python scripts/tur4_kuyruk_olustur.py ... --ad tur4c --kollar h09-uzat,h08b,b384-uzat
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

# tur1/tur2/tur3 ile ayni canli erken durdurma kurallari (protokol esitligi)
KURAL = {
    1: {"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 900},
    2: {"nan_kes": True, "min_adim": 2, "alt_sinir": {"val_bacc": 0.20}, "sabit_sn": 600,
        "ilerleme_zorunlu_sn": 900},
    3: {"nan_kes": True, "min_adim": 3, "alt_sinir": {"val_bacc": 0.25}, "sabit_sn": 900,
        "ilerleme_zorunlu_sn": 900},
}
ASAMA_EK = {1: ["--epoch", "2", "--max-ornek", "700", "--max-val", "350"], 2: ["--epoch", "3"], 3: ["--epoch", "20"]}
SON_EK = {1: "-duman", 2: "-onucus", 3: ""}
# Zaman siniri (dk): 224 px kollar tur1/tur3 K degerleri; 384 px tur2/tur3 H05 degerleri; H08b karti tam 1840-2310 s
# (egitim_sure_sn ust 3600) ve on-ucus ust 2000 s -> 20/35/75.
Z224 = {1: 15, 2: 25, 3: 60}
Z384 = {1: 30, 2: 55, 3: 100}
ZH08B = {1: 20, 2: 35, 3: 75}

K_AD = "h05-abl-a-onbellek384-img224"
K_BETIK = "varyantlar/h05-abl-a-onbellek384-img224/kos.py"
H05_BETIK = "varyantlar/h05-cozunurluk-384/kos.py"
RAKIP_BETIK = "scripts/rakip_kos.py"
H01_ARG = ["--loss", "la_tau1"]
REF_K, REF_H05 = "ebeveyn-k-onucus", "ebeveyn-h05-onucus"
H09, H09Y, H10, H08B, B384 = ("h09-metadata-fuzyon", "h09-metadata-fuzyon-384", "h10-rrc-olcek-0255",
                              "h08b-geometrik-ra-224", "baseline-onbellek384")

EB_K = {1: {"0": "20261202-223858_h05-abl-a-onbellek384-img224-duman_s0"},
        2: {"0": "20261202-230237_h05-abl-a-onbellek384-img224-onucus_s0",
            "1": "20261202-230733_h05-abl-a-onbellek384-img224-onucus_s1"},
        3: {"0": "20261203-002821_h05-abl-a-onbellek384-img224_s0", "1": "20261203-005157_h05-abl-a-onbellek384-img224_s1",
            "2": "20261203-011449_h05-abl-a-onbellek384-img224_s2"}}
EB_H05 = {1: {"0": "20261202-153931_h05-cozunurluk-384-duman_s0"},
          2: {"0": "20261202-155908_h05-cozunurluk-384-onucus_s0", "1": "20261202-160821_h05-cozunurluk-384-onucus_s1"},
          3: {"0": "20261202-174254_h05-cozunurluk-384_s0", "1": "20261202-183059_h05-cozunurluk-384_s1",
              "2": "20261202-191806_h05-cozunurluk-384_s2"}}
EB_BASE = {1: {"0": "20261201-132826_baseline-duman_s0"},
           3: {"0": "20261201-133702_baseline_s0", "1": "20261201-135513_baseline_s1", "2": "20261201-141326_baseline_s2"}}

# kol: (hipotez, kosucu, kartin ek argumanlari (H01_ARG'den sonra), etiket, ebeveyn tablosu, zaman, la_tau1 mi)
KOLLAR = {
    K_AD: ("H05", K_BETIK, ["--img", "224"],
           "TUR4 K s3,s4 (KART DEGIL): guc + ebeveyn kapisi (b) + UZAT ebeveyn seed'leri; tur3 K tam komutu aynen, yalniz --seed",
           None, Z224, True),
    REF_K: (None, K_BETIK, ["--img", "224"],
            "ebeveyn referans kolu: K komutu (varyantlar/h05-abl-a-onbellek384-img224/kos.py --loss la_tau1 --img 224, "
            "onbellek_384), asama 2; tur4 asama-2 beklenti kapisi (yon_vs/tavan/sure_orani/kollar_farkli) icin ayni oturumda olcum",
            None, Z224, True),
    REF_H05: (None, H05_BETIK, ["--img", "384"],
              "ebeveyn referans kolu (YEDEK MOD): H05 komutu (varyantlar/h05-cozunurluk-384/kos.py --loss la_tau1 --img 384, "
              "onbellek_384), asama 2", None, Z384, True),
    H09: ("H09", "varyantlar/h09-metadata-fuzyon/kos.py", ["--img", "224"],
          "H09 metadata fuzyonu (yas/cinsiyet/konum dali 2x256 BN ReLU Dropout0.4 + birlesik bas; Gessert 2020), ebeveyn K 224 px",
          EB_K, Z224, True),
    H09Y: ("H09", "varyantlar/h09-metadata-fuzyon/kos.py", ["--img", "384"],
           "H09 metadata fuzyonu YEDEK MOD (ebeveyn H05 384 px; ayri havuz)", EB_H05, Z384, True),
    H10: ("H10", "varyantlar/h10-rrc-olcek-0255/kos.py", ["--img", "224", "--rrc-olcek", "0.255,1.0"],
          "H10 RRC alt olcegi 0.08 -> 0.255 (224^2/(512*384)), ebeveyn K 224 px", EB_K, Z224, True),
    H08B: ("H08b", "varyantlar/h08b-geometrik-ra-224/kos.py", ["--img", "224", "--aug", "geo_randaug_m9"],
           "H08b yalniz-geometrik RandAugment m9 (Rotate/ShearX/ShearY/TranslateX/YRel; CJ 0.2 korunur), ebeveyn K 224 px",
           EB_K, ZH08B, True),
    B384: (None, RAKIP_BETIK, [],
           "ADALET KOLU (M3; KART DEGIL, karar yok): rakip baseline komutu aynen + onbellek_384 (rakip 256 onbellekle kostu)",
           EB_BASE, Z224, False),
}
SEEDLER = {1: ["0"], 2: ["0", "1"], 3: ["0", "1", "2"]}
UZAT_SEED = ["3", "4"]
KOSULLU = {  # --kollar secenekleri: (kol, asama, seed'ler)
    "h09-uzat": (H09, 3, UZAT_SEED), "h10-uzat": (H10, 3, UZAT_SEED), "h08b": (H08B, 3, SEEDLER[3]),
    "h08b-uzat": (H08B, 3, UZAT_SEED), "b384-uzat": (B384, 3, UZAT_SEED), "h09y-uzat": (H09Y, 3, UZAT_SEED),
}
KOSULLU_PLAN = {"tur4c": ["h09-uzat", "h10-uzat", "h08b", "h08b-uzat", "b384-uzat"],
                "tur4d": ["h09-uzat", "h10-uzat", "h08b", "h08b-uzat", "b384-uzat"],
                "tur4yc": ["h09y-uzat", "b384-uzat"]}
# plan: [(asama, [(kol, seedler), ...])]
PLANLAR = {
    "tur4a": [(1, [(H09, ["0"]), (H10, ["0"]), (H08B, ["0"]), (B384, ["0"])]),
              (2, [(REF_K, ["0", "1"]), (H09, ["0", "1"]), (H10, ["0", "1"]), (H08B, ["0", "1"])]),
              (3, [(K_AD, UZAT_SEED), (B384, SEEDLER[3])])],
    "tur4a-v2": [(3, [(K_AD, UZAT_SEED), (B384, SEEDLER[3])])],
    "tur4b": [(3, [(H09, SEEDLER[3]), (H10, SEEDLER[3])])],
    "tur4b-h09": [(3, [(H09, SEEDLER[3])])],
    "tur4b-h10": [(3, [(H10, SEEDLER[3])])],
    "tur4y": [(1, [(H09Y, ["0"]), (B384, ["0"])]),
              (2, [(REF_H05, ["0", "1"]), (H09Y, ["0", "1"])]),
              (3, [(K_AD, UZAT_SEED), (B384, SEEDLER[3]), (H09Y, SEEDLER[3])])],
    "tur4y-b": [(1, [(H09Y, ["0"])]), (2, [(REF_H05, ["0", "1"]), (H09Y, ["0", "1"])]), (3, [(H09Y, SEEDLER[3])])],
}
PLAN_ADLARI = sorted(list(PLANLAR) + list(KOSULLU_PLAN))


def komut(a, betik, asama, seed, la, ek):
    k = [a.python, betik, "--veri-kok", a.veri_kok, "--splits", "data/splits",
         "--run-dir", "{RUN_DIR}", "--seed", seed, "--asama", str(asama)] + ASAMA_EK[asama]
    k += ["--onbellek", a.onbellek_384, "--cihaz", "cuda", "--workers", str(a.workers)]
    return k + (H01_ARG if la else []) + ek


def satir(a, kol, asama, s):
    hip, betik, ek, etiket, eb, zaman, la = KOLLAR[kol]
    varyant = kol if kol in (REF_K, REF_H05) else kol + SON_EK[asama]
    ebeveyn = (eb or {}).get(asama, {}).get(s)
    return {"varyant": varyant, "seed": s, "etiket": etiket, "hipotez": hip, "ebeveyn": ebeveyn,
            "gpu_zorunlu": True, "asama": asama, "zaman_siniri_dk": float(zaman[asama]),
            "kural": json.dumps(KURAL[asama]), "komut": komut(a, betik, asama, s, la, ek)}


def plan_listesi(plan_adi, kollar=None):
    if plan_adi in PLANLAR:
        if kollar:
            raise SystemExit(f"HATA: --kollar yalniz kosullu planlarda ({sorted(KOSULLU_PLAN)})")
        return PLANLAR[plan_adi]
    if plan_adi in KOSULLU_PLAN:
        if not kollar:
            raise SystemExit(f"HATA: '{plan_adi}' kosullu plandir; --kollar ver (secenekler {KOSULLU_PLAN[plan_adi]}, sef karari)")
        kotu = [k for k in kollar if k not in KOSULLU_PLAN[plan_adi]]
        if kotu or len(set(kollar)) != len(kollar):
            raise SystemExit(f"HATA: gecersiz/tekrarli --kollar {kollar} (secenekler {KOSULLU_PLAN[plan_adi]})")
        return [(3, [(KOSULLU[k][0], KOSULLU[k][2]) for k in kollar])]
    raise SystemExit(f"HATA: bilinmeyen plan '{plan_adi}' (secenekler: {PLAN_ADLARI})")


def satirlar(a, plan_adi=None, kollar=None):
    plan_adi = plan_adi or a.plan or a.ad
    if kollar is None:
        kollar = [k for k in (a.kollar or "").split(",") if k]
    out = []
    for asama, liste in plan_listesi(plan_adi, kollar):
        for kol, seedler in liste:
            for s in seedler:
                out.append(satir(a, kol, asama, s))
    return out


def arguman(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kok", default=".", help="WS koku")
    p.add_argument("--sk", default=None, help="SK betik klasoru (kuyruk.py burada); --yalniz-yazdir'da gerekmez")
    p.add_argument("--ad", default="tur4a", help="kuyruk adi (plan adi da varsayilan olarak budur)")
    p.add_argument("--plan", default=None, choices=PLAN_ADLARI, help="plan (varsayilan: --ad)")
    p.add_argument("--kollar", default=None, help="kosullu plan (tur4c/tur4d/tur4yc) kollari, virgulle, sirali")
    p.add_argument("--veri-kok", required=True, help="acilmis isic2018 koku (mutlak yol onerilir)")
    p.add_argument("--onbellek-384", required=True, help="onbellek_384 (tur4'un butun kollari)")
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
    for b in {v[1] for v in KOLLAR.values()}:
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
            print(f"[tur4-kuyruk] {jsonl} zaten ayni {len(hedef)} satiri iceriyor — dokunulmadi.")
            return 0
        kosulmus = (kok / "runs" / "kuyruklar" / f"{a.ad}.KUYRUK.done").exists() or \
                   (kok / "runs" / "kuyruklar" / f"{a.ad}.baslat.json").exists()
        if kosulmus:
            raise SystemExit(f"HATA: '{a.ad}' kuyrugu kosulmus/baslatilmis; satirlar degistirilemez. "
                             f"Yeni ad ver (--ad {a.ad}-v2 --plan ...).")
        if not a.zorla:
            raise SystemExit(f"HATA: {jsonl} farkli satirlarla var (ornegin baska makinenin yollari ya da baska --kollar). "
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
    print(f"[tur4-kuyruk] {jsonl}: {len(hedef)} kosum (asama 1: {say[1]}, asama 2: {say[2]}, asama 3: {say[3]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
