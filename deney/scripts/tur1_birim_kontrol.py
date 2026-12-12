#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur1_birim_kontrol.py — K4 tur 1 varyantlarinin (H01/H02/H03) CPU birim kontrolleri (egitim YOK, saniyeler).

Kontroller (her biri GECTI/KALDI basar; herhangi KALDI -> rc=1):
  K0  varyant kayitlari: rakip_kos.KAYIPLAR / ORNEKLEYICILER'de yeni adlar var; argparse choices bunlari kabul ediyor.
  K1  H01 KayipLA: kucuk ornekte elle hesaplanan CE(z + log pi, y) ile eslesir; duz CE'den farkli; log_pi buffer.
  K2  H02 agirlikli CE: elle hesaplanan sum(w_y l)/sum(w_y) ile eslesir; tam veri agirliklari kart degerleriyle
      eslesir (MEL 1.287 ... VASC 10.05); varyantlar/h02-tersfrekans-ce/agirliklar.json yazilir.
  K3  pi / sayimlar YALNIZ train.csv'den: rakip_kos.split_oku (sha256 dogrulamali) ile csv sayimi ayni.
  K4  H03 ornekleyici: tam train'de bir epoch'un sinif sayilari ~ N/7 (+-6 sigma); ayni seed -> ayni sira,
      farkli seed -> farkli sira; ardisik epoch'lar farkli.
  K5  Degerlendirme yolu (statik): rakip_kos.tahmin_et softmax(model(x)) kullaniyor, kayip fonksiyonuna dokunmuyor.
  K6  (--h01-run RUN) H01 kosumunun ckpt/best.pt'sinden val alt kumesinde softmax(z) yeniden hesaplanir ve
      val_pred.csv olasiliklariyla karsilastirilir (ham z); softmax(z + log pi) ile UYUSMADIGI da gosterilir.

Okur: data/splits/train.csv, val.csv (yalniz K6), isic2018_seed42.json, onbellek (yalniz K6). test.csv OKUNMAZ.
Kullanim (WS kokunden): python scripts/tur1_birim_kontrol.py [--h01-run runs/<h01 kosumu>]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import math
import sys
from collections import Counter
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
KART_AGIRLIK = {"MEL": 1.287, "NV": 0.213, "BCC": 2.789, "AKIEC": 4.374, "BKL": 1.302, "DF": 12.41, "VASC": 10.05}


def kontrol(ad, ok, mesaj):
    SONUC.append((ad, bool(ok)))
    print(f"[{'GECTI' if ok else 'KALDI'}] {ad}: {mesaj}")


def modul_yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def train_sayim_csv():
    with open(WS / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    c = Counter(int(r["label_idx"]) for r in rows)
    return [c[k] for k in range(len(R.SINIFLAR))], rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h01-run", default=None, help="H01 kosum klasoru (ckpt/best.pt + val_pred.csv)")
    ap.add_argument("--agirlik-yaz", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    h01 = modul_yukle("h01_kos", WS / "varyantlar/h01-la-kayip/kos.py")
    h02 = modul_yukle("h02_kos", WS / "varyantlar/h02-tersfrekans-ce/kos.py")
    h03 = modul_yukle("h03_kos", WS / "varyantlar/h03-dengeli-ornekleme/kos.py")

    # K0 kayitlar
    ok = ("la_tau1" in R.KAYIPLAR and "ce_tersfrekans" in R.KAYIPLAR and "sinif_dengeli" in R.ORNEKLEYICILER)
    try:
        ns = R.arguman_ayristir(["--run-dir", "x", "--loss", "la_tau1", "--sampler", "sinif_dengeli"])
        ok = ok and ns.loss == "la_tau1" and ns.sampler == "sinif_dengeli"
        ns2 = R.arguman_ayristir(["--run-dir", "x", "--loss", "ce_tersfrekans"])
        ok = ok and ns2.loss == "ce_tersfrekans" and ns2.sampler == "yok"
    except SystemExit:
        ok = False
    kontrol("K0 kayit+argparse", ok, f"KAYIPLAR={sorted(R.KAYIPLAR)} ORNEKLEYICILER={sorted(R.ORNEKLEYICILER)}")

    # ortak kucuk ornek
    rs = np.random.RandomState(7)
    z = rs.randn(6, 7) * 2.0
    y = np.array([0, 1, 1, 5, 6, 3])
    n_kucuk = [10, 60, 8, 5, 12, 2, 3]

    # K1 H01
    pi = np.array(n_kucuk, float) / sum(n_kucuk)
    adj = z + np.log(pi)[None, :]
    lse = np.log(np.exp(adj - adj.max(1, keepdims=True)).sum(1)) + adj.max(1)
    elle = float(np.mean(lse - adj[np.arange(len(y)), y]))
    m = h01.kayip_la_tau1(SimpleNamespace(run_dir=None), n_kucuk).to("cpu")
    zt, yt = torch.tensor(z, dtype=torch.float32), torch.tensor(y)
    deger = float(m(zt, yt))
    duz = float(F.cross_entropy(zt, yt))
    buf = dict(m.named_buffers())
    kontrol("K1 H01 LA-kayip elle", abs(deger - elle) < 1e-5 and abs(deger - duz) > 1e-3 and "log_pi" in buf
            and isinstance(m, torch.nn.Module),
            f"modul={deger:.6f} elle={elle:.6f} |fark|={abs(deger - elle):.2e}; duz CE={duz:.6f}; buffer={list(buf)}")

    # K2 H02
    w = np.array([sum(n_kucuk) / (7 * c) for c in n_kucuk])
    l = lse_duz = None
    zmax = z.max(1, keepdims=True)
    lse_duz = np.log(np.exp(z - zmax).sum(1)) + zmax[:, 0]
    l = lse_duz - z[np.arange(len(y)), y]
    elle2 = float((w[y] * l).sum() / w[y].sum())
    m2 = h02.kayip_ce_tersfrekans(SimpleNamespace(run_dir=None), n_kucuk)
    deger2 = float(m2(zt, yt))
    kontrol("K2a H02 agirlikli CE elle", abs(deger2 - elle2) < 1e-5 and abs(deger2 - duz) > 1e-3,
            f"modul={deger2:.6f} elle={elle2:.6f} |fark|={abs(deger2 - elle2):.2e}; duz CE={duz:.6f}")

    # K3 sayimlar yalniz train.csv'den (rakip_kos yolu ile ayni)
    sayim_csv, tr_rows = train_sayim_csv()
    beklenen = json.loads((WS / "data/splits/isic2018_seed42.json").read_text(encoding="utf-8")).get("dosyalar", {})
    tr = R.split_oku(WS / "data/splits", "train", beklenen)
    sayim_rakip = [sum(1 for r in tr if int(r["label_idx"]) == k) for k in range(len(R.SINIFLAR))]
    kontrol("K3 sinif sayimlari train.csv", sayim_csv == sayim_rakip and sum(sayim_csv) == 8511,
            f"{dict(zip(R.SINIFLAR, sayim_csv))} (N={sum(sayim_csv)}); pi="
            f"{ {c: round(v / sum(sayim_csv), 5) for c, v in zip(R.SINIFLAR, sayim_csv)} }")

    wt = h02.tersfrekans_agirlik(sayim_rakip)
    sapma = {c: abs(v - KART_AGIRLIK[c]) / KART_AGIRLIK[c] for c, v in zip(R.SINIFLAR, wt)}
    kontrol("K2b H02 tam veri agirliklari = kart", max(sapma.values()) < 0.005,
            f"w={ {c: round(v, 4) for c, v in zip(R.SINIFLAR, wt)} } max goreli sapma {max(sapma.values()):.4f}")
    if a.agirlik_yaz:
        R.atomik_json(WS / "varyantlar/h02-tersfrekans-ce/agirliklar.json", {
            "kaynak": "data/splits/train.csv (rakip_kos.split_oku, sha256 dogrulamali)", "N": sum(sayim_rakip), "K": 7,
            "formul": "w_c = N/(K*n_c)", "sinif_sayilari": dict(zip(R.SINIFLAR, sayim_rakip)),
            "agirlik": dict(zip(R.SINIFLAR, wt)), "uretici": "scripts/tur1_birim_kontrol.py"})
        print(f"       -> varyantlar/h02-tersfrekans-ce/agirliklar.json yazildi")
    # H01 tam veri log pi de kayit icin basilir
    lp = {c: round(math.log(v / sum(sayim_rakip)), 5) for c, v in zip(R.SINIFLAR, sayim_rakip)}
    print(f"       H01 tam veri log pi = {lp}")

    # K4 H03 ornekleyici
    N, K = len(tr), 7
    sig = math.sqrt(N * (1 / K) * (1 - 1 / K))

    def ornek(seed, epoch_say=2):
        g = torch.Generator(); g.manual_seed(seed)
        s = h03.ornekleyici_sinif_dengeli(SimpleNamespace(run_dir=None), tr, g)
        return [list(iter(s)) for _ in range(epoch_say)]

    e0 = ornek(0); e0b = ornek(0); e1 = ornek(1)
    etk = [int(r["label_idx"]) for r in tr]
    hist = [Counter(etk[i] for i in ep) for ep in e0 + e1]
    dengeli = all(abs(h[k] - N / K) <= 6 * sig for h in hist for k in range(K)) and all(len(ep) == N for ep in e0 + e1)
    kontrol("K4a H03 epoch sinif sayilari ~dengeli", dengeli,
            f"beklenen {N / K:.0f} +- {sig:.1f} (6 sigma={6 * sig:.0f}); s0 ep1={[hist[0][k] for k in range(K)]} "
            f"s0 ep2={[hist[1][k] for k in range(K)]} s1 ep1={[hist[2][k] for k in range(K)]}")
    kontrol("K4b H03 seed bagliligi", e0 == e0b and e0[0] != e1[0] and e0[0] != e0[1],
            f"ayni seed ayni={e0 == e0b}, s0!=s1={e0[0] != e1[0]}, ep1!=ep2={e0[0] != e0[1]}")
    ws, _, nc = h03.ornek_agirliklari(tr)
    kontrol("K4c H03 agirlik 1/n_c train.csv", all(abs(ws[i] - 1.0 / sayim_csv[etk[i]]) < 1e-15 for i in range(N)),
            f"n_c={[nc[k] for k in range(K)]}")

    # K5 degerlendirme yolu statik
    src = inspect.getsource(R.tahmin_et)
    kontrol("K5 degerlendirme yolu ham z", "softmax(logit" in src and "kayip" not in src,
            "rakip_kos.tahmin_et: p = softmax(model(x)); kayip fonksiyonu degerlendirme yolunda yok")

    # K6 H01 ckpt -> softmax(z) == val_pred
    if a.h01_run:
        rd = Path(a.h01_run)
        if not rd.is_absolute():
            rd = WS / rd
        import timm
        cfg = json.loads((rd / "rakip_config.json").read_text(encoding="utf-8"))
        ck = torch.load(rd / "ckpt" / "best.pt", map_location="cpu")
        model = timm.create_model(ck["model"], pretrained=False, num_classes=ck["num_classes"])
        model.load_state_dict(ck["state_dict"]); model.eval()
        va = R.split_oku(WS / cfg["splits"], "val", beklenen)
        va = R.tabakali_alt_kume(va, cfg["max_val"])
        dc = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg["data_cfg"].items()}
        tf = R.degerlendirme_donusumu(SimpleNamespace(img=cfg["img"]), dc)
        ob = Path(cfg["onbellek"]); ob = ob if ob.is_absolute() else WS / ob
        ds = R.LezyonVeriOnbellek(va, ob, tf)
        xs = torch.stack([ds[i][0] for i in range(len(ds))])
        with torch.inference_mode():
            zz = torch.cat([model(xs[i:i + 64]) for i in range(0, len(xs), 64)]).float()
        p_ham = torch.softmax(zz, 1).numpy()
        meta = json.loads((rd / "kayip_meta.json").read_text(encoding="utf-8"))
        lpi = torch.tensor([meta["log_pi"][c] for c in R.SINIFLAR])
        p_ayar = torch.softmax(zz + lpi, 1).numpy()
        with open(rd / "val_pred.csv", encoding="utf-8", newline="") as f:
            vp = list(csv.DictReader(f))
        assert [r["image_id"] for r in vp] == [r["image_id"] for r in va]
        p_csv = np.array([[float(r[f"p_{c}"]) for c in R.SINIFLAR] for r in vp])
        tah = np.array([int(r["tahmin_idx"]) for r in vp])
        d_ham = float(np.abs(p_ham - p_csv).max()); d_ayar = float(np.abs(p_ayar - p_csv).max())
        kontrol("K6 H01 cikarim = softmax(ham z)", d_ham < 1e-4 and d_ayar > 1e-2 and (p_ham.argmax(1) == tah).all(),
                f"{len(va)} val goruntusu: max|softmax(z) - val_pred|={d_ham:.2e}; "
                f"max|softmax(z+log pi) - val_pred|={d_ayar:.3f}; argmax=tahmin_idx {bool((p_ham.argmax(1) == tah).all())} "
                f"(egitim pi kaynagi: kayip_meta.json n_train={meta['n_train']})")

    kaldi = [s for s, o in SONUC if not o]
    print(f"\n[tur1-birim] {len(SONUC) - len(kaldi)}/{len(SONUC)} GECTI" + (f"; KALDI: {kaldi}" if kaldi else ""))
    return 1 if kaldi else 0


if __name__ == "__main__":
    sys.exit(main())
