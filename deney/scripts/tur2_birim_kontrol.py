#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur2_birim_kontrol.py — K4 tur 2 varyantlarinin (H04/H05/H06; ebeveyn H01 la_tau1) CPU birim kontrolleri.
Egitim YOK (saniyeler). Her varyantin TEK degiskenini ve ebeveynle geri kalan HER SEYIN ayniligini sinar.
Her kontrol GECTI/KALDI/ATLANDI basar; herhangi KALDI -> rc=1.

  K0  kayitlar: rakip_kos.KAYIPLAR["la_tau1"] H01 kosucusunun AYNI fonksiyon nesnesi (modul olarak yuklendi, kopya yok);
      ARTIRMALAR'da randaug_m9 / standart_sog; argparse kabul ediyor; varyant dosyalarinda KayipLA kopyasi yok.
  K1  H04 RandAugment: (a) hat = RRC, HFlip, VFlip, RandAugment, ColorJitter(0.8-1.2 x3), ToTensor, Normalize;
      (b) auto_augment=None iken egitim_hatti == rakip_kos.artirma_standart (dizge + ayni tohumla tensorler bit-bit);
      (c) RandAugment cikarilinca kalan ogeler ebeveyn hattiyla ayni dizge; (d) RA parametreleri n=2, m=9, mstd=0.5,
      p=0.5, 15 'inc' islem; (e) ayni seed -> ayni tensor, farkli seed -> farkli, ayni seed'de ebeveynden farkli (R5).
  K2  H05 384 px: (a) --img 384 hatlari, "(384, 384)" -> "(224, 224)" degisimiyle ebeveyn dizgeleriyle AYNI (egitim+deg.);
      (b) param sayisi 224/384'te ayni (4 016 515); (c) kosucu 256'lik onbellegi REDDEDER, 384'lugu kabul eder;
      (d) onbellek_384 meta: kisa_kenar 384, boyut [512,384], tamam, split_sha256 = onbellek_256 = split json, ayni indeks;
      (e) ayni satir ayni goruntu: 384 kaydi 341x256'ya indirildiginde 256 kaydina yakin (ort |fark| < 4 gri duzey).
  K3  H06 Shades of Gray: (a) bagimsiz float64 referansla max |fark| <= 1 gri duzey; (b) tum-gri goruntu kimlik;
      (c) renk dokumlu goruntude kanal-arasi fark kuculur; (d) egitim hatti = [SoG, ebeveyn standart hatti (ayni dizge)];
      (e) degerlendirme yamasi yalniz yamala() sonrasi etkin, [SoG, ebeveyn deg. hatti]; (f) ayni seed'de
      H06(x) == ebeveyn_hatti(SoG(x)) bit-bit (SoG tek fark).
  K4  kayip/pi: la_tau1'in log pi'si train.csv'den; runs/<H01 s0>/kayip_meta.json ile ayni (runs yoksa ATLANDI — Colab).
  K5  komut tek-degisken: tur2/tur2b plan satirlari, tur1.jsonl'deki H01 satirlariyla (asama 1/3) ve kuyruk-ici
      ebeveyn-h01-onucus koluyla (asama 2) arguman-arguman karsilastirilir; tek fark kartin argumani(lari);
      ebeveyn-h01-onucus == tur1 h01-la-kayip-onucus; kuyruk/tur2*.jsonl varsa plana esit.
  K6  plasebo korumalari: kart argumani olmadan kosucu (alt surec) reddeder; H05 256'lik onbellekle reddeder.
  --log-denetim RUN...: verilen kosum klasorlerinde kart "Ek denetim (log)" maddeleri + metrics.json (val_ var, test_ yok,
      param sayisi, onbellek kisa kenari).

Okur: data/splits/{train,val}.csv, isic2018_seed42.json, onbellek(ler) (yalniz train/val/resmi_val), kuyruk/tur1.jsonl,
      runs/<H01 s0>/kayip_meta.json. test.csv OKUNMAZ.
Kullanim (WS kokunden):
  python scripts/tur2_birim_kontrol.py [--onbellek data/onbellek_256 --onbellek-384 data/onbellek_384]
  python scripts/tur2_birim_kontrol.py --log-denetim runs/<kosum> [runs/<kosum> ...]
  python scripts/tur2_birim_kontrol.py --kuyruk-log tur2          # kuyruktaki butun damgali kosumlar (Colab betigi)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))
import rakip_kos as R  # noqa: E402

SONUC = []
PARAM = 4016515
H01_S0 = "20261202-115232_h01-la-kayip_s0"
DC = {"interpolation": "bicubic", "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
CJ = "ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2), saturation=(0.8, 1.2), hue=None)"
COLAB = SimpleNamespace(veri_kok="/content/isic34/data/isic2018", onbellek="/content/isic34/data/onbellek_256",
                        onbellek_384="/content/isic34/data/onbellek_384", python="python", workers=2, plan=None, ad="tur2")


def kontrol(ad, ok, mesaj):
    durum = "ATLANDI" if ok is None else ("GECTI" if ok else "KALDI")
    SONUC.append((ad, durum))
    print(f"[{durum}] {ad}: {mesaj}")


def modul_yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


def tohum(s):
    import numpy as np
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def ornek_goruntuler(onbellek: Path | None, n=4):
    """val'in ilk n goruntusu (onbellekten); onbellek yoksa sentetik renkli goruntuler."""
    import numpy as np
    from PIL import Image
    if onbellek and (onbellek / "goruntuler_u8.npy").exists():
        with open(WS / "data/splits/val.csv", encoding="utf-8", newline="") as f:
            ids = [r["image_id"] for r in csv.DictReader(f)][:n]
        with open(onbellek / "indeks.csv", encoding="utf-8", newline="") as f:
            idx = {r["image_id"]: int(r["satir"]) for r in csv.DictReader(f)}
        arr = np.load(onbellek / "goruntuler_u8.npy", mmap_mode="r")
        return [Image.fromarray(np.array(arr[idx[i]])) for i in ids], f"val ilk {n} ({onbellek.name})"
    rs = np.random.RandomState(3)
    return [Image.fromarray((rs.rand(256, 341, 3) * [255, 180, 120]).astype("uint8")) for _ in range(n)], "sentetik"


def tensor_esit(a, b):
    import torch
    return all(torch.equal(x, y) for x, y in zip(a, b))


def uygula(tf, ims, s):
    tohum(s)
    return [tf(im) for im in ims]


def arg_sozluk(komut):
    """[python, betik, --a, v, ...] -> (betik, {--a: v}); deger almayan bayrak yok (tum argumanlar degerli)."""
    betik, kalan = komut[1], komut[2:]
    assert len(kalan) % 2 == 0, f"tek sayida arguman: {kalan}"
    d = {}
    for i in range(0, len(kalan), 2):
        assert kalan[i].startswith("--") and kalan[i] not in d, f"bozuk arguman listesi: {kalan}"
        d[kalan[i]] = kalan[i + 1]
    return betik, d


def fark(var, ref):
    ek = {k: v for k, v in var.items() if k not in ref}
    eksik = {k: v for k, v in ref.items() if k not in var}
    degisen = {k: (ref[k], var[k]) for k in var if k in ref and var[k] != ref[k]}
    return ek, eksik, degisen


# ───────────────────────────── log denetimi ─────────────────────────────
def log_denetim(dirs):
    for d in dirs:
        d = Path(d)
        d = d if d.is_absolute() else WS / d
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        v = c["varyant"]
        log = (d / "stdout.log").read_text(encoding="utf-8", errors="replace") if (d / "stdout.log").exists() else ""
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8")) if (d / "metrics.json").exists() else {}
        i_e, i_d = log.find("egitim donusumu:"), log.find("degerlendirme donusumu:")
        eg = log[i_e:i_d] if i_e >= 0 and i_d > i_e else ""
        dg = log[i_d:i_d + 800] if i_d >= 0 else ""
        sorun = []
        if not any(k.startswith("val_") for k in m):
            sorun.append("metrics.json'da val_ anahtari yok")
        if any(k.startswith("test") for k in m):
            sorun.append("metrics.json'da test anahtari VAR (M4 ihlali)")
        if m.get("param_sayisi") != PARAM:
            sorun.append(f"param_sayisi {m.get('param_sayisi')} != {PARAM}")
        bek_ob = 384 if v.startswith("h05") else 256
        if m.get("onbellek_kisa_kenar") != bek_ob:
            sorun.append(f"onbellek_kisa_kenar {m.get('onbellek_kisa_kenar')} != {bek_ob}")
        if "OutOfMemory" in log or "out of memory" in log:
            sorun.append("CUDA OOM izi")
        if v.startswith("h04"):
            if not ("RandAugment" in eg and CJ in eg):
                sorun.append("egitim donusumunde RandAugment + ColorJitter birlikte yok")
            if "RandAugment" in dg:
                sorun.append("degerlendirmede RandAugment var")
        elif v.startswith("h05"):
            for s in ("kisa_kenar=384 boyut=[512, 384]", "RandomResizedCropAndInterpolation(size=(384, 384)",
                      "Resize(size=(384, 384)", "[h05] bellek_meta"):
                if s not in log:
                    sorun.append(f"log'da yok: {s}")
        elif v.startswith("h06"):
            ilk_e = eg.split("Compose(", 1)[-1].strip().splitlines()[0].strip() if "Compose(" in eg else ""
            ilk_d = dg.split("Compose(", 1)[-1].strip().splitlines()[0].strip() if "Compose(" in dg else ""
            if ilk_e != "ShadesOfGray(p=6)" or ilk_d != "ShadesOfGray(p=6)":
                sorun.append(f"ilk ogeler egitim='{ilk_e}' deg='{ilk_d}' (ShadesOfGray(p=6) bekleniyor)")
            if "[h06] SoG saglik ozet" not in log:
                sorun.append("SoG saglik logu yok")
        kontrol(f"LOG {d.name}", not sorun,
                f"varyant={v} val_bacc={m.get('val_bacc')} param={m.get('param_sayisi')} ob={m.get('onbellek_kisa_kenar')} "
                f"egitim_sure_sn={m.get('egitim_sure_sn')}" + (f"; SORUN: {sorun}" if sorun else ""))


# ───────────────────────────── ana ─────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onbellek", default=str(WS / "data/onbellek_256"))
    ap.add_argument("--onbellek-384", default=str(WS / "data/onbellek_384"))
    ap.add_argument("--log-denetim", nargs="+", default=None)
    ap.add_argument("--kuyruk-log", default=None, help="bu kuyruga ait butun damgali kosumlarin log denetimi (orn. tur2)")
    a = ap.parse_args()

    if a.kuyruk_log:
        dirs = []
        for d in sorted((WS / "runs").glob("*/")):
            c = d / "config.json"
            if c.exists() and (d / ".done").exists() and json.loads(c.read_text(encoding="utf-8")).get("kuyruk") == a.kuyruk_log:
                dirs.append(d)
        if not dirs:
            print(f"[tur2-birim] kuyruk '{a.kuyruk_log}' icin damgali kosum yok")
            return 3
        a.log_denetim = (a.log_denetim or []) + [str(d) for d in dirs]
    if a.log_denetim:
        log_denetim(a.log_denetim)
        return _bitir()

    import numpy as np
    import torch

    ob256 = Path(a.onbellek)
    ob384 = Path(a.onbellek_384)
    h01 = modul_yukle("h01_la_kayip_kos", WS / "varyantlar/h01-la-kayip/kos.py")
    deger_orijinal = R.degerlendirme_donusumu
    h04 = modul_yukle("h04_kos", WS / "varyantlar/h04-randaugment/kos.py")
    h05 = modul_yukle("h05_kos", WS / "varyantlar/h05-cozunurluk-384/kos.py")
    h06 = modul_yukle("h06_kos", WS / "varyantlar/h06-renk-sog/kos.py")

    # K0
    ok = (R.KAYIPLAR.get("la_tau1") is h01.kayip_la_tau1 and h04.H01 is h01 and h05.H01 is h01 and h06.H01 is h01
          and "randaug_m9" in R.ARTIRMALAR and "standart_sog" in R.ARTIRMALAR
          and R.degerlendirme_donusumu is deger_orijinal)
    try:
        ns = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--aug", "randaug_m9"])
        ns2 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--aug", "standart_sog"])
        ns3 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--img", "384"])
        ok = ok and ns.aug == "randaug_m9" and ns2.aug == "standart_sog" and ns3.img == 384 and ns3.aug == "standart"
    except SystemExit:
        ok = False
    kopya = [p for p in ("h04-randaugment", "h05-cozunurluk-384", "h06-renk-sog")
             if any(s in (WS / "varyantlar" / p / "kos.py").read_text(encoding="utf-8") for s in ("class KayipLA", "cross_entropy"))]
    kontrol("K0 kayit+argparse+kopya yok", ok and not kopya,
            f"la_tau1 nesnesi = h01 kos.py fonksiyonu ({R.KAYIPLAR['la_tau1'].__code__.co_filename.split('varyantlar')[-1]}); "
            f"ARTIRMALAR={sorted(R.ARTIRMALAR)}; deg. donusumu import sonrasi orijinal={R.degerlendirme_donusumu is deger_orijinal}; "
            f"KayipLA kopyasi olan dosya: {kopya or 'yok'}")

    ims, kaynak = ornek_goruntuler(ob256 if ob256.exists() else None)
    a224 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--aug", "randaug_m9"])
    std = R.artirma_standart(a224, DC)

    # K1 H04
    a224.run_dir = None
    t4 = h04.artirma_randaug_m9(a224, DC)
    adlar = [type(t).__name__ for t in t4.transforms]
    ok_a = (adlar == ["RandomResizedCropAndInterpolation", "RandomHorizontalFlip", "RandomVerticalFlip", "RandAugment",
                      "ColorJitter", "MaybeToTensor", "Normalize"] and str(t4.transforms[4]) == CJ)
    kontrol("K1a H04 hat sirasi + ColorJitter korundu", ok_a, f"{adlar}; CJ={t4.transforms[4]}")
    t4_yok = h04.egitim_hatti(a224, DC, None, force_color_jitter=True)
    esit_diz = str(t4_yok) == str(std)
    esit_ten = tensor_esit(uygula(t4_yok, ims, 11), uygula(std, ims, 11))
    kontrol("K1b H04 fabrika esdegerligi (AA=None) = artirma_standart", esit_diz and esit_ten,
            f"dizge esit={esit_diz}; ayni tohumla {len(ims)} goruntu ({kaynak}) tensor bit-bit esit={esit_ten} "
            f"(timm create_transform force_color_jitter kabul etmiyor -> transforms_imagenet_train dogrudan)")
    kalan = [str(t) for t in t4.transforms if type(t).__name__ != "RandAugment"]
    kontrol("K1c H04 RandAugment disindaki ogeler ebeveynle ayni", kalan == [str(t) for t in std.transforms],
            f"{len(kalan)} oge karsilastirildi")
    ra = t4.transforms[3]
    ops = [o.name for o in ra.ops]
    ok_d = (ra.num_layers == 2 and all(o.magnitude == 9 and o.magnitude_std == 0.5 and o.prob == 0.5 for o in ra.ops)
            and len(ops) == 15 and "PosterizeIncreasing" in ops and "SolarizeIncreasing" in ops and ra.choice_weights is None)
    kontrol("K1d H04 RandAugment parametreleri", ok_d,
            f"n={ra.num_layers} m={ra.ops[0].magnitude} mstd={ra.ops[0].magnitude_std} p={ra.ops[0].prob} "
            f"agirlik={ra.choice_weights} islemler({len(ops)})={ops}")
    x0, x0b, x1, xs = uygula(t4, ims, 0), uygula(t4, ims, 0), uygula(t4, ims, 1), uygula(std, ims, 0)
    ok_e = tensor_esit(x0, x0b) and not tensor_esit(x0, x1) and not tensor_esit(x0, xs)
    kontrol("K1e H04 seed bagliligi + degisiklik etkin (R5)", ok_e,
            f"ayni seed ayni={tensor_esit(x0, x0b)}, s0!=s1={not tensor_esit(x0, x1)}, H04!=ebeveyn (ayni seed)={not tensor_esit(x0, xs)}")

    # K2 H05
    a384 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--img", "384"])
    e224, e384 = str(R.artirma_standart(a224, DC)), str(R.artirma_standart(a384, DC))
    d224, d384 = str(deger_orijinal(a224, DC)), str(deger_orijinal(a384, DC))
    ok_a = ("RandomResizedCropAndInterpolation(size=(384, 384)" in e384 and "Resize(size=(384, 384)" in d384
            and e384.replace("(384, 384)", "(224, 224)") == e224 and d384.replace("(384, 384)", "(224, 224)") == d224)
    kontrol("K2a H05 tek fark boyut (egitim + degerlendirme)", ok_a,
            "384 dizgeleri '(384, 384)'->'(224, 224)' degisimiyle ebeveyn dizgeleriyle ayni" if ok_a else f"{e384}\n{d384}")
    import timm
    p224 = sum(p.numel() for p in timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=7).parameters())
    kontrol("K2b H05 param sayisi ayni", p224 == PARAM, f"{p224} (cozunurluk parametre sayisini degistirmez; metrics.json duman denetimi)")
    red = kabul = None
    try:
        h05.onbellek_denetle(str(ob256))
        red = False
    except SystemExit as e:
        red = "kisa_kenar=256" in str(e)
    if ob384.exists():
        try:
            h05.onbellek_denetle(str(ob384)); kabul = True
        except SystemExit:
            kabul = False
    kontrol("K2c H05 kosucu onbellek korumasi", red and kabul is not False,
            f"256 reddedildi={red}; 384 kabul={kabul if kabul is not None else 'onbellek_384 yok'}")
    if (ob384 / "onbellek.json").exists() and (ob256 / "onbellek.json").exists():
        m256 = json.loads((ob256 / "onbellek.json").read_text(encoding="utf-8"))
        m384 = json.loads((ob384 / "onbellek.json").read_text(encoding="utf-8"))
        sj = json.loads((WS / "data/splits/isic2018_seed42.json").read_text(encoding="utf-8"))["dosyalar"]
        with open(ob256 / "indeks.csv", encoding="utf-8", newline="") as f:
            i256 = [(r["image_id"], r["satir"], r["bolum"]) for r in csv.DictReader(f)]
        with open(ob384 / "indeks.csv", encoding="utf-8", newline="") as f:
            i384 = [(r["image_id"], r["satir"], r["bolum"]) for r in csv.DictReader(f)]
        ok_d = (m384["kisa_kenar"] == 384 and m384["boyut_wh"] == [512, 384] and m384["tamam"]
                and m384["split_sha256"] == m256["split_sha256"] and all(sj.get(k) == v for k, v in m384["split_sha256"].items())
                and m384["n"] == m256["n"] and i384 == i256 and m384["interpolasyon"] == m256["interpolasyon"]
                and set(m384["bolumler"]) == {"train", "val", "resmi_val"})
        kontrol("K2d H05 onbellek_384 meta = onbellek_256 (split, indeks, interpolasyon)", ok_d,
                f"384: kisa={m384['kisa_kenar']} boyut={m384['boyut_wh']} n={m384['n']} tamam={m384['tamam']} "
                f"interp={m384['interpolasyon']}; split_sha256 esit={m384['split_sha256'] == m256['split_sha256']}; "
                f"indeks esit={i384 == i256}; bolumler={m384['bolumler']}")
        from PIL import Image
        A = np.load(ob256 / "goruntuler_u8.npy", mmap_mode="r")
        B = np.load(ob384 / "goruntuler_u8.npy", mmap_mode="r")
        sec = [0, 1, len(i256) // 2, len(i256) - 1]
        farklar = [float(np.abs(np.asarray(Image.fromarray(np.array(B[k])).resize((341, 256), Image.BICUBIC), dtype=np.float64)
                                - np.asarray(A[k], dtype=np.float64)).mean()) for k in sec]
        kontrol("K2e H05 ayni satir = ayni goruntu", max(farklar) < 4.0,
                f"satirlar {sec}: ort |384->341x256 - 256| = {[round(x, 2) for x in farklar]} gri duzey")
    else:
        kontrol("K2d H05 onbellek_384 meta", None, f"{ob384}/onbellek.json yok (Colab'da onbellek_olustur sonrasi kosulur)")

    # K3 H06
    def sog_ref(im):  # bagimsiz uygulama: float64, np.power, formul kartindaki gibi
        x = np.asarray(im, dtype=np.float64)
        e = np.power(np.power(x, 6).reshape(-1, 3).mean(0), 1 / 6)
        g = 1.0 / (math.sqrt(3) * e / np.linalg.norm(e))
        return np.clip(x * g, 0, 255)
    from PIL import Image
    rs = np.random.RandomState(5)
    test_ims = list(ims) + [Image.fromarray((rs.rand(64, 80, 3) * [250, 140, 90]).astype("uint8"))]
    sog = h06.ShadesOfGray(6)
    mx = max(float(np.abs(np.asarray(sog(im), dtype=np.float64) - sog_ref(im)).max()) for im in test_ims)
    kontrol("K3a H06 SoG = bagimsiz referans", mx <= 1.0, f"max |fark| = {mx:.3f} gri duzey ({len(test_ims)} goruntu; {kaynak} + sentetik)")
    gri = Image.fromarray(np.tile((rs.rand(40, 50, 1) * 255).astype("uint8"), (1, 1, 3)))
    kontrol("K3b H06 tum-gri goruntu kimlik", np.array_equal(np.asarray(sog(gri)), np.asarray(gri)), "R=G=B -> g=(1,1,1)")
    renkli = Image.fromarray(np.clip(np.asarray(test_ims[0], dtype=np.float64) * [1.25, 0.9, 0.7], 0, 255).astype("uint8"))
    o = np.asarray(renkli, dtype=np.float64).reshape(-1, 3).mean(0)
    s = np.asarray(sog(renkli), dtype=np.float64).reshape(-1, 3).mean(0)
    kontrol("K3c H06 renk dokumu azalir", (s.max() - s.min()) < (o.max() - o.min()),
            f"kanal ort once={o.round(1).tolist()} sonra={s.round(1).tolist()}")
    a6 = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--aug", "standart_sog"])
    t6 = R.ARTIRMALAR["standart_sog"](a6, DC)
    ok_d = (len(t6.transforms) == 2 and repr(t6.transforms[0]) == "ShadesOfGray(p=6)"
            and str(t6.transforms[1]) == str(R.artirma_standart(a6, DC)))
    kontrol("K3d H06 egitim hatti = [SoG, ebeveyn hatti]", ok_d, str(t6).splitlines()[1].strip() + " + ebeveyn standart dizgesi")
    once = R.degerlendirme_donusumu is deger_orijinal
    h06.degerlendirme_yamala()
    t6d = R.degerlendirme_donusumu(a6, DC)
    ok_e = (once and repr(t6d.transforms[0]) == "ShadesOfGray(p=6)" and str(t6d.transforms[1]) == str(deger_orijinal(a6, DC)))
    R.degerlendirme_donusumu = deger_orijinal  # surecte temiz birak
    kontrol("K3e H06 degerlendirme yamasi = [SoG, ebeveyn deg.] (yalniz yamala() sonrasi)", ok_e,
            f"yamadan once orijinal={once}; yama sonrasi ilk oge={t6d.transforms[0]}")
    std6 = R.artirma_standart(a6, DC)
    ok_f = tensor_esit(uygula(t6, ims, 7), uygula(std6, [sog(im) for im in ims], 7))
    kontrol("K3f H06 SoG tek fark (tensor)", ok_f, "ayni tohumla H06(x) == ebeveyn_hatti(SoG(x)) bit-bit")

    # K4 kayip / pi
    with open(WS / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        lab = [int(r["label_idx"]) for r in csv.DictReader(f)]
    say = [lab.count(k) for k in range(len(R.SINIFLAR))]
    mdl = R.KAYIPLAR["la_tau1"](SimpleNamespace(run_dir=None), say)
    lp = {c: float(v) for c, v in zip(R.SINIFLAR, mdl.log_pi)}
    km = WS / "runs" / H01_S0 / "kayip_meta.json"
    if km.exists():
        ref = json.loads(km.read_text(encoding="utf-8"))
        mxd = max(abs(lp[c] - ref["log_pi"][c]) for c in R.SINIFLAR)
        kontrol("K4 la_tau1 log pi = H01 s0 kayip_meta", mxd < 1e-6 and ref["n_train"] == sum(say),
                f"max |fark| = {mxd:.2e}; n_train {sum(say)} vs {ref['n_train']}; sayimlar={dict(zip(R.SINIFLAR, say))}")
    else:
        kontrol("K4 la_tau1 log pi = H01 s0 kayip_meta", None, f"{km} yok (Colab: tur1 kosumlari bu VM'de yok); "
                f"train.csv sayimlari={dict(zip(R.SINIFLAR, say))}")

    # K5 komut tek-degisken
    tk = modul_yukle("tur2_kuyruk_olustur", WS / "scripts/tur2_kuyruk_olustur.py")
    plan = tk.satirlar(COLAB, "tur2") + tk.satirlar(COLAB, "tur2b")
    t1 = [json.loads(s) for s in (WS / "kuyruk/tur1.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    t1h = {(j["asama"], j["seed"]): j for j in t1 if j["varyant"].startswith("h01-la-kayip")}
    refk = {j["seed"]: j for j in plan if j["varyant"] == tk.REF_AD}
    BEK = {"h04": ({"--aug": "randaug_m9"}, {}), "h05": ({"--img": "384"}, {"--onbellek": COLAB.onbellek_384}),
           "h06": ({"--aug": "standart_sog"}, {})}
    sorun = []
    for j in plan:
        if j["varyant"] == tk.REF_AD:
            t1j = t1h[(2, j["seed"])]
            b1, d1 = arg_sozluk(j["komut"]); b2, d2 = arg_sozluk(t1j["komut"])
            if (b1, d1) != (b2, d2) or j["kural"] != t1j["kural"] or j["zaman_siniri_dk"] != t1j["zaman_siniri_dk"]:
                sorun.append(f"{tk.REF_AD} s{j['seed']} != tur1 {t1j['varyant']}: {fark(d1, d2)}")
            continue
        ref = refk[j["seed"]] if j["asama"] == 2 else t1h[(j["asama"], j["seed"])]
        bv, dv = arg_sozluk(j["komut"]); br, dr = arg_sozluk(ref["komut"])
        ek, eksik, degisen = fark(dv, dr)
        bek_ek, bek_deg = BEK[j["varyant"][:3]]
        if ek != bek_ek or eksik or {k: v[1] for k, v in degisen.items()} != bek_deg or br != tk.H01_BETIK:
            sorun.append(f"{j['varyant']} s{j['seed']}: ek={ek} eksik={eksik} degisen={degisen}")
        if j["ebeveyn"] != tk.EBEVEYN[j["asama"]][j["seed"]] or j["kural"] != ref["kural"]:
            sorun.append(f"{j['varyant']} s{j['seed']}: ebeveyn/kural uyusmuyor")
        rd = WS / "runs" / j["ebeveyn"]
        if (WS / "runs").exists() and any((WS / "runs").glob("2026*")) and rd.exists():
            c = json.loads((rd / "config.json").read_text(encoding="utf-8")); dn = json.loads((rd / ".done").read_text(encoding="utf-8"))
            if dn.get("rc") != 0 or not c["varyant"].startswith("h01-la-kayip") or str(c["seed"]) != j["seed"]:
                sorun.append(f"ebeveyn {j['ebeveyn']} damga/varyant/seed uyusmuyor")
    say_ = {}
    for j in plan:
        say_[j["varyant"]] = say_.get(j["varyant"], 0) + 1
    kontrol("K5 komutlar: tek fark kartin argumani; ref kolu = tur1 H01", not sorun,
            f"{len(plan)} satir (tur2 {len(tk.satirlar(COLAB, 'tur2'))} + tur2b {len(tk.satirlar(COLAB, 'tur2b'))}); "
            f"kollar={say_}" + (f"; SORUN: {sorun}" if sorun else ""))
    for ad in ("tur2", "tur2b"):
        jp = WS / "kuyruk" / f"{ad}.jsonl"
        if jp.exists():
            mevcut = [json.loads(s) for s in jp.read_text(encoding="utf-8").splitlines() if s.strip()]
            kontrol(f"K5b kuyruk/{ad}.jsonl = plan (Colab yollari)", mevcut == tk.satirlar(COLAB, ad), f"{len(mevcut)} satir")
        else:
            kontrol(f"K5b kuyruk/{ad}.jsonl = plan", None, "dosya henuz yok")

    # K6 plasebo korumalari (alt surec; --veri-kok /yok -> koruma calismazsa da egitim baslamaz)
    def red_mi(betik, ek, beklenen):
        r = subprocess.run([sys.executable, betik, "--veri-kok", str(WS / "YOK_KLASOR"), "--run-dir",
                            str(WS / "runs" / "_birim_kontrol_bos"), "--cihaz", "cpu"] + ek,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(WS))
        cikti = (r.stdout or "") + (r.stderr or "")
        return r.returncode != 0 and beklenen in cikti, cikti.strip().splitlines()[-1][:110] if cikti.strip() else ""
    durum = [
        ("h04 --aug yok", *red_mi("varyantlar/h04-randaugment/kos.py", ["--loss", "la_tau1"], "plasebo")),
        ("h04 --loss yok", *red_mi("varyantlar/h04-randaugment/kos.py", ["--aug", "randaug_m9"], "--loss la_tau1")),
        ("h05 --img yok", *red_mi("varyantlar/h05-cozunurluk-384/kos.py", ["--loss", "la_tau1", "--onbellek", str(ob384)], "plasebo")),
        ("h05 onbellek_256", *red_mi("varyantlar/h05-cozunurluk-384/kos.py",
                                     ["--loss", "la_tau1", "--img", "384", "--onbellek", str(ob256)], "kisa_kenar=256")),
        ("h06 --aug yok", *red_mi("varyantlar/h06-renk-sog/kos.py", ["--loss", "la_tau1"], "plasebo")),
    ]
    bos = WS / "runs" / "_birim_kontrol_bos"
    if bos.exists():
        import shutil
        shutil.rmtree(bos, ignore_errors=True)
    kontrol("K6 plasebo/yanlis-onbellek korumalari", all(d[1] for d in durum),
            "; ".join(f"{d[0]}: {'reddedildi' if d[1] else 'REDDEDILMEDI'}" for d in durum))
    return _bitir()


def _bitir():
    kaldi = [s for s, d in SONUC if d == "KALDI"]
    atl = [s for s, d in SONUC if d == "ATLANDI"]
    gecti = sum(1 for _, d in SONUC if d == "GECTI")
    print(f"\n[tur2-birim] {gecti}/{len(SONUC)} GECTI" + (f"; ATLANDI: {atl}" if atl else "") + (f"; KALDI: {kaldi}" if kaldi else ""))
    return 1 if kaldi else 0


if __name__ == "__main__":
    sys.exit(main())
