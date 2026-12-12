#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_hakem_ek.py — Faz 5 tur 1 hakem (review.md R3, R4, R6, R8, R9, R13, R14, R15) icin ek KESIF analizleri.
(makale icin sonradan eklendi — deney-gelistirici, 2026-12-04)  KESIF — sonradan, on-kayitsiz, karar uretmez.

EGITIM / YENIDEN CIKARIM / YENI TEST DEGERLENDIRMESI YOK. Yalniz kayitli dosyalar:
  test: runs/*-test_s<0-2>/test_pred.csv (+ metadata'li kollarda test_pred_{meta,yas,cinsiyet,konum}_maskeli.csv) + metrics.json
  val : runs/<kaynak>/val_pred.csv + metrics.json (test'e giren ayni kaynak kosumlar; makale_ortak.kayitlar)
  sonuclar/k5-test-kol-ozet.csv, sonuclar/tur4-metadata-tek.csv (+ .colab kopyasi) — yalniz aktarma/denetim.
data/splits/test.csv ve Task3_Test_* ACILMAZ (makale_ortak audit kancasi). Sonuc: external alt kume uyeligi (dataset sutunu) yalniz
bu kilitli dosyalarda oldugundan external alt kumede GORUNTU-DUZEYI bootstrap HESAPLANAMAZ; external BAcc metrics.json
alt_grup.kaynak_external_bacc'tan (k5-test-kol-ozet alt_kaynak_external_bacc ile ayni tanim) okunur, belirsizlik tohum-duzeyi t-GA ile.

Istatistik:
  bootstrap = k5_test_analiz.bootstrap IMPORT (B=10 000, tohum 20261203, 500'luk parca, sinif-tabakali, ayni indeksler); Delta* = seed
    ortalamasi; %95 GA = 2.5/97.5 yuzdelik; p = k5_test_analiz.p_iki (B=10 000'de alt sinir 2/(B+1) = 0.0002).
  AUC bootstrap: AYNI indeks dizisi (ayni rng cagri sirasi) burada yeniden uretilir; esitlik, bu indekslerle hesaplanan BAcc'nin
    k5_test_analiz.bootstrap ciktisiyla birebir ayniligiyla DENETLENIR (meta.json). AUC = OvR, esitlikler 0.5 (roc_auc_score ile ayni),
    pred dosyasindaki 6 ondalikli olasiliktan; nokta tahmini metrics.json (tam hassasiyet) ile karsilastirilir.
  tohum-duzeyi GA = eslestirilmis t, n=3, df=2: Delta +- t_{0.975,2} * sd/sqrt(3) (t_{0.975,2} = 4.303).
pLA: yhat = argmax[log p - tau log pi], pi = train.csv sayimlari (makale_posthoc_la.onsel; H01 kayip_meta ile denetimli), log tabani 5e-7.
tau taramasi: TAUS asagida; tau* YALNIZ val'den secilir (seed basina ve ortak = seed ortalamasi); esitlikte 1'e en yakin, sonra kucuk tau
  (KOSUMDAN ONCE yazildi). Test'te tau secimi YOK; test'te tum tau degerleri yalniz betimsel duyarlilik tablosu olarak verilir.

ON-YAZILI BEKLENTILER (kosumdan once; KESIF, karar uretmez):
  E1 tohum-duzeyi t-GA, ayni Delta icin bootstrap GA'dan genis olmali (P2 icin review R8 ~[+0.8, +11.9]).
  E2 K-H01, H01-baseline256 ve B384-baseline256 makro AUC farklarinin bootstrap GA'si 0'i kapsamali (|dAUC| < 0.01).
  E3 tau* (val) her iki rakipte 1 civarinda (0.75-1.5) olmali (Menon 2021: tau=1 BAcc-optimal Bayes kurali).
  E4 K - (B384+pLA tau*) GA'si 0'i kapsamali (tau=1'de +0.54 [-1.32, +2.37]).
  E5 Maskeli BAcc'lar tam ile goruntu-tek eslek arasinda olmali (tam >= maskeli; maskeli >= goruntu-tek beklenmez, olcudur).
Denetimler (basarisizsa rc 2): P1/P2/PH-K/PH-H09K/PH-meta-ustu Delta ve bootstrap GA'si onceki CSV'lerle birebir; tau=1 tahminleri
  makale_posthoc_la.postla ile ayni; tau=0 = kayitli argmax; maskeli pred BAcc = metrics test_bacc_<mod>; replike indekslerle BAcc = bootstrap.
Ciktilar: sonuclar/makale-hakem-ek.csv, makale-hakem-ek.md, makale-hakem-ek.meta.json
Kullanim (DWS kokunden): python scripts/makale_hakem_ek.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

PH = O.modul_yukle("makale_posthoc_la", Path(__file__).resolve().parent / "makale_posthoc_la.py")
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
TABAN = 5e-7
MASKE = {"meta": "_meta_maskeli", "yas": "_yas_maskeli", "cinsiyet": "_cinsiyet_maskeli", "konum": "_konum_maskeli"}
MASKE_METRIK = {"meta": "test_bacc_meta_maskeli", "yas": "test_bacc_yas_maskeli", "cinsiyet": "test_bacc_cinsiyet_maskeli",
                "konum": "test_bacc_konum_maskeli"}
META_ESLEK = [("H09@K", "K"), ("H09-384", "H05"), ("B384-meta", "B384")]  # (metadata'li kol, goruntu-tek eslegi)
AUC_KOLLAR = ["baseline256", "B384", "H01", "K", "H05", "H09@K", "B384-meta"]
AUC_KARS = [("K", "H01"), ("H05", "K"), ("H01", "baseline256"), ("H09@K", "K"), ("B384", "baseline256"),
            ("B384-meta", "B384")]  # son satir R9 metnindeki B384-meta 0.961 icin baglam
ALANLAR = ["madde", "review", "bolum", "ad", "V", "R", "metrik", "sinif", "destek", "n_seed", "V_ort", "V_seed", "R_ort", "R_seed",
           "delta", "delta_seed", "std", "t_p", "tga95_alt", "tga95_ust", "ga95_alt", "ga95_ust", "p_boot", "B", "tohum", "kaynak",
           "not", "etiket"]


def f6(x):
    return O.f6(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else ""


def seedstr(v):
    return ";".join(f"{x:.6f}" for x in v)


def tga(ds):
    """eslestirilmis t, df=n-1 -> (sd, p, alt, ust)."""
    import numpy as np
    from scipy import stats
    ds = np.asarray(ds, dtype=float)
    n = len(ds)
    sd = float(ds.std(ddof=1))
    se = sd / math.sqrt(n)
    tk = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(ds.mean()) / se, n - 1)) if se > 0 else float("nan")
    return sd, p, float(ds.mean() - tk * se), float(ds.mean() + tk * se)


def satir(**k):
    r = {a: "" for a in ALANLAR}
    r.update({"B": "", "tohum": "", "etiket": O.ETIKET})
    r.update(k)
    return r


def fark_satiri(madde, review, bolum, ad, V, R, vv, rv, boot_d=None, metrik="bacc", kaynak="", not_="", sinif="", destek=""):
    """vv, rv: seed degerleri (s0-s2). boot_d: (B,) Delta* dizisi ya da None."""
    import numpy as np
    vv, rv = np.asarray(vv, float), np.asarray(rv, float)
    ds = vv - rv
    sd, p, a, u = tga(ds)
    r = satir(madde=madde, review=review, bolum=bolum, ad=ad, V=V, R=R, metrik=metrik, sinif=sinif, destek=destek, n_seed=len(ds),
              V_ort=f6(float(vv.mean())), V_seed=seedstr(vv), R_ort=f6(float(rv.mean())), R_seed=seedstr(rv),
              delta=f6(float(ds.mean())), delta_seed=seedstr(ds), std=f6(sd), t_p=f6(p), tga95_alt=f6(a), tga95_ust=f6(u),
              kaynak=kaynak, **{"not": not_})
    if boot_d is not None:
        r.update(ga95_alt=f6(float(np.percentile(boot_d, 2.5))), ga95_ust=f6(float(np.percentile(boot_d, 97.5))),
                 p_boot=f6(O.A.p_iki(boot_d)), B=O.A.B_VARS, tohum=O.A.TOHUM)
    return r


def pla(P, log_pi, tau):
    import numpy as np
    return (np.log(np.clip(P, TABAN, None)) - tau * log_pi[None, :]).argmax(1)


def tau_sec(degerler):
    """degerler: {tau: bacc} -> tau* (en iyi; esitlikte |tau-1| en kucuk, sonra kucuk tau)."""
    en = max(degerler.values())
    aday = [t for t, v in degerler.items() if abs(v - en) < 1e-12]
    return sorted(aday, key=lambda t: (abs(t - 1.0), t))[0]


# ───────────────────────── AUC bootstrap (ayni indeksler) ─────────────────────────
def indeks_parcalari(y, B, tohum, parca):
    """k5_test_analiz.bootstrap ile AYNI rng cagri sirasi -> her parca icin W (n, N) tekrar sayilari."""
    import numpy as np
    rng = np.random.default_rng(tohum)
    siniflar = sorted(set(int(c) for c in y))
    idx_c = {c: np.flatnonzero(y == c) for c in siniflar}
    N = len(y)
    for bas in range(0, B, parca):
        n = min(parca, B - bas)
        W = np.zeros(n * N, dtype=np.float64)
        for c in siniflar:
            ii = idx_c[c][rng.integers(0, len(idx_c[c]), size=(n, len(idx_c[c])))]
            W += np.bincount((ii + (np.arange(n) * N)[:, None]).ravel(), minlength=n * N)
        yield bas, n, W.reshape(n, N)


def auc_hazirla(y, s, c):
    import numpy as np
    o = np.argsort(s, kind="stable")
    ss = s[o]
    bas = np.concatenate([[0], np.flatnonzero(np.diff(ss) != 0) + 1])
    pos = (y[o] == c)
    return o, bas, pos, int(pos.sum()), int((~pos).sum())


def auc_agirlikli(W, haz):
    import numpy as np
    o, bas, pos, npos, nneg = haz
    Wo = W[:, o]
    Gp = np.add.reduceat(Wo * pos, bas, axis=1)
    Gn = np.add.reduceat(Wo * (~pos), bas, axis=1)
    alt = np.cumsum(Gn, axis=1) - Gn
    return (Gp * (alt + 0.5 * Gn)).sum(1) / (npos * nneg)


def auc_boot(y, Pler, dogru_den, boot_ref):
    """Pler: {anahtar: P}. -> ({anahtar: (7, B) AUC}, {anahtar: (7,) nokta AUC}, max|BAcc_replika - bootstrap|)."""
    import numpy as np
    B, T_, PR = O.A.B_VARS, O.A.TOHUM, O.A.PARCA
    K = len(O.SINIF)
    haz = {a: [auc_hazirla(y, P[:, c], c) for c in range(K)] for a, P in Pler.items()}
    out = {a: np.empty((K, B)) for a in Pler}
    nokta = {a: np.array([auc_agirlikli(np.ones((1, len(y))), h)[0] for h in haz[a]]) for a in Pler}
    nc = np.array([np.sum(y == c) for c in range(K)], float)
    maxfark = 0.0
    dk, dm = dogru_den  # denetim: (anahtarlar, (k, N) bool)
    for bas, n, W in indeks_parcalari(y, B, T_, PR):
        for a in Pler:
            for c in range(K):
                out[a][c, bas:bas + n] = auc_agirlikli(W, haz[a][c])
        # replika BAcc = k5 bootstrap ?
        ba = np.stack([sum((W[:, y == c] * dm[i][y == c]).sum(1) / nc[c] for c in range(K)) / K for i in range(len(dk))])
        maxfark = max(maxfark, float(np.max(np.abs(ba.astype(np.float32) - boot_ref[:, bas:bas + n]))))
    return out, nokta, maxfark


def main():
    import numpy as np
    n_tr, log_pi, d_logpi = PH.onsel()
    SON, DEN, GIR = [], {}, {}
    ok_tum = True

    # ───────── yukle ─────────
    veri = {}
    for bolum in ("test", "val"):
        kay, ids, y = O.kayitlar(bolum)
        veri[bolum] = (kay, ids, y)
        GIR[bolum] = [k["pred_yol"] for k in kay]

    kol_ozet = {r["kol"]: r for r in csv.DictReader(open(O.SONUC / "k5-test-kol-ozet.csv", encoding="utf-8"))}
    onceki_ph = {(r["bolum"], r["ad"]): r for r in csv.DictReader(open(O.SONUC / "makale-posthoc-la.csv", encoding="utf-8"))}
    onceki_k5 = {r["ad"]: r for r in csv.DictReader(open(O.SONUC / "k5-test-karsilastirma.csv", encoding="utf-8"))}

    for bolum in ("test", "val"):
        kay, ids, y = veri[bolum]
        den = {"tau1_ph_farkli_karar": 0, "tau0_argmax_farkli": 0, "maske_bacc_metrics_maxfark": 0.0, "maske_pred_sayisi": 0}
        tah, P_ = {}, {}
        for k in kay:
            a = (k["kol"], k["seed"])
            tah[a], P_[a] = k["t"], k["P"]
            if k["kol"] in ("baseline256", "B384", "B384-meta"):
                for tau in TAUS:
                    tah[(f"{k['kol']}+pLA@{tau:g}", k["seed"])] = pla(k["P"], log_pi, tau)
                den["tau1_ph_farkli_karar"] += int((tah[(f"{k['kol']}+pLA@1", k["seed"])] != PH.postla(k["P"], log_pi, PH.TABAN)).sum())
                den["tau0_argmax_farkli"] += int((tah[(f"{k['kol']}+pLA@0", k["seed"])] != k["t"]).sum())
            if bolum == "test" and k["kol"] in [m for m, _ in META_ESLEK]:
                for mod, ek in MASKE.items():
                    yol = O.WS / Path(k["pred_yol"]).parent / f"test_pred{ek}.csv"
                    i2, y2, t2, P2 = O.pred_tam(yol)
                    if i2 != ids or not np.array_equal(y2, y):
                        raise SystemExit(f"HATA: {yol}: id/etiket sirasi farkli")
                    tah[(f"{k['kol']}|{mod}", k["seed"])] = t2
                    den["maske_bacc_metrics_maxfark"] = max(den["maske_bacc_metrics_maxfark"],
                                                             abs(O.bacc(y, t2) - float(k["metrik"][MASKE_METRIK[mod]])))
                    den["maske_pred_sayisi"] += 1
                    GIR[bolum].append(str(yol.relative_to(O.WS)).replace("\\", "/"))
        if den["tau1_ph_farkli_karar"] or den["tau0_argmax_farkli"] or den["maske_bacc_metrics_maxfark"] > 1e-9:
            ok_tum = False

        # ── tau secimi (yalniz val) ──
        if bolum == "val":
            secim = {}
            for kol in ("baseline256", "B384"):
                tb = {tau: [O.bacc(y, tah[(f"{kol}+pLA@{tau:g}", s)]) for s in O.S3] for tau in TAUS}
                secim[kol] = {"seed": {s: tau_sec({tau: tb[tau][i] for tau in TAUS}) for i, s in enumerate(O.S3)},
                              "ortak": tau_sec({tau: float(np.mean(tb[tau])) for tau in TAUS})}
            DEN["tau_secim_val"] = secim
        secim = DEN["tau_secim_val"] if "tau_secim_val" in DEN else None
        veri[bolum] = (kay, ids, y, tah, P_, den)

    # tau* uygulanmis tahminler (val secimi -> val ve test)
    secim = DEN["tau_secim_val"]
    for bolum in ("test", "val"):
        kay, ids, y, tah, P_, den = veri[bolum]
        for kol in ("baseline256", "B384"):
            for s in O.S3:
                tah[(f"{kol}+pLA@tau*seed", s)] = tah[(f"{kol}+pLA@{secim[kol]['seed'][s]:g}", s)]
                tah[(f"{kol}+pLA@tau*ortak", s)] = tah[(f"{kol}+pLA@{secim[kol]['ortak']:g}", s)]
        # takma adlar (onceki betikle ayni adlar)
        for kol in ("baseline256", "B384", "B384-meta"):
            for s in O.S3:
                tah[(f"{kol}+pLA", s)] = tah[(f"{kol}+pLA@1", s)]

    # ───────── bootstrap ve satirlar ─────────
    for bolum in ("test", "val"):
        kay, ids, y, tah, P_, den = veri[bolum]
        anahtar = sorted(tah)
        idx = {a: i for i, a in enumerate(anahtar)}
        dogru = np.stack([tah[a] == y for a in anahtar])
        boot = O.A.bootstrap(y, dogru, O.A.B_VARS, O.A.TOHUM)
        tam = {a: O.bacc(y, tah[a]) for a in anahtar}
        metr = {(k["kol"], k["seed"]): k["metrik"] for k in kay}
        sup = {c: int(np.sum(y == i)) for i, c in enumerate(O.SINIF)}

        def vals(ad):
            return [tam[(ad, s)] for s in O.S3]

        def bd(V, R):
            return (boot[[idx[(V, s)] for s in O.S3]] - boot[[idx[(R, s)] for s in O.S3]]).mean(axis=0)

        def kars(madde, review, ad, V, R, not_=""):
            r = fark_satiri(madde, review, bolum, ad, V, R, vals(V), vals(R), bd(V, R), not_=not_)
            SON.append(r)
            return r

        # 1 (R6)
        kars("1", "R6", "K-(b256+pLA)", "K", "baseline256+pLA", "tau=1; ayni bootstrap indeksleri")
        kars("1", "R6", "H09K-(b256+pLA)", "H09@K", "baseline256+pLA", "tau=1; ayni bootstrap indeksleri")

        # 2 (R8) tohum-duzeyi t-GA (bootstrap GA'si yaninda)
        r2 = {}
        for ad, V, R in (("P1", "K", "B384"), ("P2", "H09@K", "B384-meta"), ("PH-K", "K", "B384+pLA"),
                         ("PH-H09K", "H09@K", "B384-meta+pLA"), ("PH-meta-ustu", "H09@K", "B384+pLA")):
            r2[ad] = kars("2", "R8", ad, V, R, "tga95 = eslestirilmis t, n=3, df=2 (tohum-duzeyi); ga95 = goruntu bootstrap")
        p1 = float(r2["P1"]["delta"])
        for tur, ust in (("bootstrap", float(r2["PH-K"]["ga95_ust"])), ("t", float(r2["PH-K"]["tga95_ust"]))):
            SON.append(satir(madde="2", review="R8", bolum=bolum, ad=f"P1-egitim-payi-ust-sinir ({tur})", V="PH-K ga95_ust",
                             R="P1 delta", metrik="oran", n_seed=3, V_ort=f6(ust), R_ort=f6(p1), delta=f6(ust / p1),
                             **{"not": f"P1 kazancinin egitim-zamani LA'ya (pLA'nin otesine) atfedilebilecek payinin ust siniri = "
                                       f"PH-K {tur} GA ust / P1 delta (nokta)"}))
        # dogrulama onceki CSV'ler
        dg = {}
        for ad, (ref, refad) in {"P1": (onceki_k5, "P1"), "P2": (onceki_k5, "P2"), "PH-K": (onceki_ph, (bolum, "PH-K")),
                                 "PH-H09K": (onceki_ph, (bolum, "PH-H09K")),
                                 "PH-meta-ustu": (onceki_ph, (bolum, "PH-meta-ustu"))}.items():
            if ref is onceki_k5 and bolum != "test":
                continue
            rr = ref[refad]
            dg[ad] = max(abs(float(r2[ad][a]) - float(rr[a])) for a in ("delta", "ga95_alt", "ga95_ust"))
        den["onceki_csv_maxfark"] = dg
        if any(v > 5e-6 for v in dg.values()):
            ok_tum = False

        # 3 (R9) AUC bootstrap
        Pler = {(kol, s): P_[(kol, s)] for kol in AUC_KOLLAR for s in O.S3}
        dk = anahtar[:4]
        aucb, aucn, mf = auc_boot(y, Pler, (dk, dogru[[idx[a] for a in dk]]), boot[[idx[a] for a in dk]])
        den["auc_indeks_replika_bacc_maxfark"] = mf
        if mf > 1e-6:
            ok_tum = False
        mkey = "test_auc_makro" if bolum == "test" else "val_auc_makro"
        den["auc_makro_pred_vs_metrics_maxfark"] = max(abs(float(aucn[(kol, s)].mean()) - float(metr[(kol, s)][mkey]))
                                                       for kol in AUC_KOLLAR for s in O.S3)
        for V, R in AUC_KARS:
            for sinif, sel in (("makro", None), ("MEL", 0), ("DF", O.SINIF.index("DF"))):
                def nk(kol):
                    return [float(aucn[(kol, s)].mean() if sel is None else aucn[(kol, s)][sel]) for s in O.S3]
                bb = np.mean([(aucb[(V, s)].mean(0) if sel is None else aucb[(V, s)][sel]) -
                              (aucb[(R, s)].mean(0) if sel is None else aucb[(R, s)][sel]) for s in O.S3], axis=0)
                nt = ""
                if sel is None:
                    mv = np.mean([float(metr[(V, s)][mkey]) for s in O.S3]) - np.mean([float(metr[(R, s)][mkey]) for s in O.S3])
                    nt = f"metrics.json (tam hassasiyet) makro dAUC = {mv:+.6f}; satirdaki V/R/delta pred (6 ondalik) dosyasindan"
                elif bolum == "test":
                    ck = f"test_auc_{sinif}"
                    mv = np.mean([float(metr[(V, s)][ck]) for s in O.S3]) - np.mean([float(metr[(R, s)][ck]) for s in O.S3])
                    nt = f"metrics.json {sinif} dAUC = {mv:+.6f}; satirdaki degerler pred (6 ondalik) dosyasindan"
                SON.append(fark_satiri("3", "R9", bolum, f"dAUC {V}-{R}", V, R, nk(V), nk(R), bb, metrik="auc", sinif=sinif,
                                       destek=sup[sinif] if sinif in sup else "", not_=nt))

        # 4 (R3) B384-baseline256 ve K-H01: BAcc + sinif recall + external
        for ad, V, R in (("I-onbellek", "B384", "baseline256"), ("I-kaynak", "K", "H01")):
            kars("4", "R3", ad, V, R, "bolum'e gore val->test tersine donus")
            for ci, c in enumerate(O.SINIF):
                rv = [float(np.mean(tah[(V, s)][y == ci] == ci)) for s in O.S3]
                rr = [float(np.mean(tah[(R, s)][y == ci] == ci)) for s in O.S3]
                r = fark_satiri("4", "R3", bolum, f"{ad} recall", V, R, rv, rr, metrik="recall", sinif=c, destek=sup[c],
                                not_=f"BAcc katkisi (puan) = delta/7*100 = {100 * (np.mean(rv) - np.mean(rr)) / 7:+.3f}")
                SON.append(r)
            if bolum == "test":
                ev = [float(metr[(V, s)]["alt_grup"]["kaynak_external_bacc"]) for s in O.S3]
                er = [float(metr[(R, s)]["alt_grup"]["kaynak_external_bacc"]) for s in O.S3]
                SON.append(fark_satiri("4", "R3", bolum, f"{ad} external", V, R, ev, er, metrik="external_bacc",
                                       destek=metr[(V, "0")]["alt_grup"]["kaynak_external_n"],
                                       kaynak="metrics.json alt_grup.kaynak_external_bacc",
                                       not_="goruntu bootstrap HESAPLANAMADI: external uyeligi yalniz kilitli test.csv'de"))

        # 5 (R14) external metadata ciftleri (yalniz test)
        if bolum == "test":
            for M, G in META_ESLEK:
                ev = [float(metr[(M, s)]["alt_grup"]["kaynak_external_bacc"]) for s in O.S3]
                er = [float(metr[(G, s)]["alt_grup"]["kaynak_external_bacc"]) for s in O.S3]
                for kol, v in ((M, ev), (G, er)):
                    if abs(np.mean(v) - float(kol_ozet[kol]["alt_kaynak_external_bacc"])) > 1e-12:
                        ok_tum = False
                SON.append(fark_satiri("5", "R14", bolum, f"external {M}-{G}", M, G, ev, er, metrik="external_bacc",
                                       destek=metr[(M, "0")]["alt_grup"]["kaynak_external_n"],
                                       kaynak="metrics.json alt_grup.kaynak_external_bacc (= k5-test-kol-ozet alt_kaynak_external_bacc)",
                                       not_="goruntu bootstrap HESAPLANAMADI: external uyeligi (dataset sutunu) yalniz kilitli "
                                            "test.csv / Task3_Test_* dosyalarinda; yalniz tohum-duzeyi t-GA"))

        # 6 (R15) tau taramasi
        for kol in ("baseline256", "B384"):
            for tau in TAUS:
                v = vals(f"{kol}+pLA@{tau:g}")
                SON.append(satir(madde="6", review="R15", bolum=bolum, ad="tau-tarama", V=f"{kol}+pLA tau={tau:g}", metrik="bacc",
                                 n_seed=3, V_ort=f6(float(np.mean(v))), V_seed=seedstr(v),
                                 **{"not": "tau=0 = ham argmax; tau=1 = makale-posthoc-la" +
                                           ("; TEST: betimsel, tau SECILMEDI" if bolum == "test" else "")}))
            ts, to = secim[kol]["seed"], secim[kol]["ortak"]
            for tur, ad in (("seed", f"{kol}+pLA@tau*seed"), ("ortak", f"{kol}+pLA@tau*ortak")):
                v = vals(ad)
                tstr = ";".join(f"{ts[s]:g}" for s in O.S3) if tur == "seed" else f"{to:g}"
                SON.append(satir(madde="6", review="R15", bolum=bolum, ad=f"tau*-{tur}", V=ad, metrik="bacc", n_seed=3,
                                 V_ort=f6(float(np.mean(v))), V_seed=seedstr(v),
                                 **{"not": f"tau* (val'den) = {tstr}" + ("; VAL: secim ayni veride, iyimser" if bolum == "val" else "")}))
        for R in ("B384+pLA@tau*ortak", "B384+pLA@tau*seed", "baseline256+pLA@tau*ortak", "baseline256+pLA@tau*seed"):
            kars("6", "R15", f"K-({R})", "K", R, "tau* yalniz val'den" + ("; VAL: secim ayni veride, iyimser" if bolum == "val" else ""))

        # 8 (R4) maskeli (yalniz test)
        if bolum == "test":
            for M, G in META_ESLEK:
                dtam = float(np.mean(vals(M)) - np.mean(vals(G)))
                kars("8", "R4", f"{M}(tam)-{G}", M, G, "tam metadata kazanci (payda)")
                for mod in MASKE:
                    Vm = f"{M}|{mod}"
                    vm = vals(Vm)
                    for s, v in zip(O.S3, vm):
                        if abs(v - float(metr[(M, s)][MASKE_METRIK[mod]])) > 1e-9:
                            ok_tum = False
                    if abs(np.mean(vm) - float(kol_ozet[M][MASKE_METRIK[mod]])) > 1e-12:
                        ok_tum = False
                    r = kars("8", "R4", f"{M}({mod}-maskeli)-{G}", Vm, G, "")
                    oran = float(r["delta"]) / dtam
                    r["not"] = (f"maskeli kazanc / tam kazanc = {oran:.3f} ({100 * float(r['delta']):+.2f} / {100 * dtam:+.2f} puan); "
                                f"kaynak metrics {MASKE_METRIK[mod]} = k5-test-kol-ozet")
                    kars("8", "R4", f"{M}(tam)-{M}({mod}-maskeli)", M, Vm, "maskelemenin maliyeti")
                    SON.append(satir(madde="8", review="R4", bolum=bolum, ad=f"{M} {mod}-maskeli oran", V=Vm, R=G, metrik="oran",
                                     n_seed=3, V_ort=f6(float(r["delta"])), R_ort=f6(dtam), delta=f6(oran),
                                     **{"not": "(maskeli - goruntu-tek) / (tam - goruntu-tek), seed ortalamalarindan; GA'siz"}))
            kars("8", "R4", "H09K(meta-maskeli)-(B384+pLA)", "H09@K|meta", "B384+pLA", "R4 metnindeki ~+3.2")
        DEN[bolum] = den

    # 7 (R13) metadata-tek LR — aktarma
    mt = {r["metrik"]: r for r in csv.DictReader(open(O.SONUC / "tur4-metadata-tek.csv", encoding="utf-8"))}
    mc = {r["metrik"]: r for r in csv.DictReader(open(O.SONUC / "tur4-metadata-tek.csv.colab-20261203-164135", encoding="utf-8"))}
    for m in ("val_bacc", "val_auc_makro"):
        SON.append(satir(madde="7", review="R13", bolum="val", ad="metadata-tek LR", V="LR(18 metadata ozn.)", metrik=m.replace("val_", ""),
                         n_seed=1, V_ort=mt[m]["deger"], R_ort=f6(1 / 7) if m == "val_bacc" else "0.500000",
                         kaynak="sonuclar/tur4-metadata-tek.csv (scripts/tur4_metadata_tek.py; yerel)",
                         **{"not": f"AKTARMA, yeni hesap degil. {mt['model']['not']}; oznitelikler: {mt['oznitelikler']['not']}; "
                                   f"R_ort = sans duzeyi; Colab kopyasi {mc[m]['deger']} (sklearn surum farki, tahlil-tur4.md:55,176); "
                                   "baglam tahlil-tur4.md:107: metadata+dataset -> sinif 0.433; dataset -> sinif 0.303"}))

    # ───────── yaz ─────────
    p_csv, p_md, p_meta = O.SONUC / "makale-hakem-ek.csv", O.SONUC / "makale-hakem-ek.md", O.SONUC / "makale-hakem-ek.meta.json"
    O.csv_yaz(p_csv, SON, ALANLAR)
    md_yaz(p_md, SON, DEN, ok_tum)
    meta = O.damga(__file__, [p_csv, p_md], GIR, {"tau_grid": TAUS, "log_pi": dict(zip(O.SINIF, log_pi.tolist())),
                                                  "max_d_logpi_H01": d_logpi, "denetim": DEN, "denetim_ok": ok_tum,
                                                  "makale_posthoc_la_sha256": O.sha256(Path(PH.__file__))})
    p_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[hakem-ek] {len(SON)} satir -> {p_csv.name}; denetim_ok={ok_tum}")
    print(f"[hakem-ek] denetim {json.dumps(DEN, default=str)}")
    return 0 if ok_tum else 2


def pp(x, nd=2):
    return f"{100 * float(x):+.{nd}f}" if x not in ("", None) else "—"


def md_yaz(yol, S, DEN, ok):
    def bul(**k):
        return [r for r in S if all(r[a] == v for a, v in k.items())]

    def ga(r):
        return f"[{pp(r['ga95_alt'])}, {pp(r['ga95_ust'])}]" if r["ga95_alt"] else "—"

    def tg(r):
        return f"[{pp(r['tga95_alt'])}, {pp(r['tga95_ust'])}]" if r["tga95_alt"] else "—"

    def sd(r):
        return " / ".join(f"{100 * float(x):+.2f}" for x in r["delta_seed"].split(";")) if r["delta_seed"] else "—"

    def fark_tab(rows, auc=False):
        L = ["| bölüm | ad | V | R | V | R | Δ | seed Δ | %95 GA bootstrap | p_boot | %95 GA tohum-t | t p |",
             "|---|---|---|---|---:|---:|---:|---|---|---:|---|---:|"]
        f = (lambda x: f"{float(x):.4f}") if auc else (lambda x: f"{100 * float(x):.2f}")
        for r in rows:
            d = (f"{float(r['delta']):+.4f}" if auc else pp(r["delta"]))
            L.append(f"| {r['bolum']} | {r['ad']}{' ' + r['sinif'] if r['sinif'] else ''} | {r['V']} | {r['R']} | {f(r['V_ort'])} | "
                     f"{f(r['R_ort'])} | **{d}** | "
                     + (" / ".join(f"{float(x):+.4f}" for x in r['delta_seed'].split(';')) if auc else sd(r))
                     + f" | {('[' + f'{float(r['ga95_alt']):+.4f}, {float(r['ga95_ust']):+.4f}' + ']') if auc and r['ga95_alt'] else ga(r)} | "
                       f"{(f'{float(r['p_boot']):.4f}' if r['p_boot'] else '—')} | "
                     + (f"[{float(r['tga95_alt']):+.4f}, {float(r['tga95_ust']):+.4f}]" if auc else tg(r))
                     + f" | {(f'{float(r['t_p']):.3f}' if r['t_p'] else '—')} |")
        return L

    L = ["# Hakem ek analizleri (Faz 5 tur 1) — KEŞİF", "",
         f"**{O.ETIKET}.** Kayıtlı `test_pred*.csv` / `val_pred.csv` / `metrics.json` dosyalarının sonradan analizidir; yeni eğitim, çıkarım "
         "ya da test değerlendirmesi yoktur (ikinci test açılışı değildir). K5 kararını değiştirmez; Holm düzeltmesi yok.", "",
         "*`scripts/makale_hakem_ek.py` (makale için sonradan eklendi — deney-gelistirici) · bootstrap `k5_test_analiz.bootstrap` import "
         f"(B={O.A.B_VARS}, tohum {O.A.TOHUM}, sınıf-tabakalı, aynı indeksler) · tohum-t GA: eşleştirilmiş t, n=3, df=2 "
         "(t₀.₉₇₅ = 4.303) · birimler BAcc/recall için puan (×100), AUC için ham fark*", "",
         f"Denetimler: {'**hepsi GEÇTİ**' if ok else '**KALDI** (meta.json)'} — önceki CSV'lerle P1/P2/PH-* birebir; τ=1 = "
         "`makale_posthoc_la`; τ=0 = kayıtlı argmax; maskeli pred BAcc = metrics; AUC için yeniden üretilen indekslerle BAcc = "
         f"bootstrap (max |fark| test {DEN['test']['auc_indeks_replika_bacc_maxfark']:.1e}, val {DEN['val']['auc_indeks_replika_bacc_maxfark']:.1e}).", ""]
    L += ["## 1. (R6) K ve H09@K − (baseline256 + pLA, τ=1)", ""] + fark_tab(bul(madde="1")) + [""]
    L += ["## 2. (R8) Tohum düzeyi %95 GA (eşleştirilmiş t, df=2) — bootstrap GA'nın yanında", ""] + \
         fark_tab([r for r in bul(madde="2") if r["metrik"] == "bacc"]) + [""]
    for r in [r for r in bul(madde="2") if r["metrik"] == "oran"]:
        L.append(f"- {r['bolum']} · {r['ad']}: {pp(r['V_ort'])} / {pp(r['R_ort'])} = **{float(r['delta']):.3f}**")
    L += ["", "## 3. (R9) AUC farkları — bootstrap GA (aynı indeksler; pred 6-ondalık olasılıklardan)", ""] + \
         fark_tab(bul(madde="3"), auc=True) + ["", "Makro satırlarında metrics.json (tam hassasiyet) farkı `not` sütununda (CSV). "
                                               f"Makro AUC pred↔metrics max |fark| (kol-seed): test {DEN['test']['auc_makro_pred_vs_metrics_maxfark']:.1e}, "
                                               f"val {DEN['val']['auc_makro_pred_vs_metrics_maxfark']:.1e}.", ""]
    L += ["## 4. (R3) B384 − baseline256 ve K − H01: BAcc, sınıf recall, external", ""] + \
         fark_tab([r for r in bul(madde="4") if r["metrik"] in ("bacc", "external_bacc")]) + ["",
         "| bölüm | fark | sınıf | destek | V recall | R recall | Δ (puan) | seed Δ | tohum-t GA | BAcc katkısı (puan) |",
         "|---|---|---|---:|---:|---:|---:|---|---|---:|"]
    for r in [r for r in bul(madde="4") if r["metrik"] == "recall"]:
        L.append(f"| {r['bolum']} | {r['ad']} | {r['sinif']} | {r['destek']} | {float(r['V_ort']):.3f} | {float(r['R_ort']):.3f} | "
                 f"{pp(r['delta'])} | {sd(r)} | {tg(r)} | {r['not'].split('= ')[-1]} |")
    L += ["", "## 5. (R14) External alt küme (n=316) — tüm metadata çiftleri", "",
          "Görüntü-düzeyi bootstrap **hesaplanamadı**: external üyeliği (`dataset` sütunu) yalnız kilitli `data/splits/test.csv` / "
          "`Task3_Test_*` dosyalarında; bu betikler onları açamaz (audit kancası). Belirsizlik yalnız tohum-t GA.", ""] + \
         fark_tab(bul(madde="5")) + [""]
    L += ["## 6. (R15) pLA τ duyarlılığı (τ* yalnız val'den)", "", "| bölüm | kol | " + " | ".join(f"τ={t:g}" for t in TAUS) + " |",
          "|---|---|" + "---:|" * len(TAUS)]
    for b in ("val", "test"):
        for kol in ("baseline256", "B384"):
            v = {r["V"]: r for r in bul(madde="6", ad="tau-tarama", bolum=b)}
            L.append(f"| {b} | {kol} | " + " | ".join(f"{100 * float(v[f'{kol}+pLA tau={t:g}']['V_ort']):.2f}" for t in TAUS) + " |")
    L += ["", f"τ* (val): {json.dumps(DEN['tau_secim_val'])}", ""]
    for r in bul(madde="6"):
        if r["ad"].startswith("tau*"):
            L.append(f"- {r['bolum']} · {r['V']}: BAcc {100 * float(r['V_ort']):.2f} (seed {r['V_seed']}) — {r['not']}")
    L += [""] + fark_tab([r for r in bul(madde="6") if r["ad"].startswith("K-")]) + [""]
    L += ["## 7. (R13) Metadata-tek lojistik regresyon (aktarma)", ""]
    for r in bul(madde="7"):
        L.append(f"- {r['metrik']}: **{float(r['V_ort']):.4f}** (şans {float(r['R_ort']):.3f}) — {r['not']} Kaynak: {r['kaynak']}")
    L += ["", "## 8. (R4) Maskeli test değerlendirmesi (ön-kayıtlı ikincil sayılar; oran ve GA KEŞİF)", "",
          "| kol | görüntü-tek eşlek | tam | tümü-maskeli | yaş-maskeli | cinsiyet-maskeli | konum-maskeli | eşlek BAcc |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for M, G in META_ESLEK:
        t = bul(madde="8", ad=f"{M}(tam)-{G}")[0]
        mm = {mod: bul(madde="8", ad=f"{M}({mod}-maskeli)-{G}")[0] for mod in MASKE}
        L.append(f"| {M} | {G} | {100 * float(t['V_ort']):.2f} | " + " | ".join(f"{100 * float(mm[m]['V_ort']):.2f}" for m in MASKE) +
                 f" | {100 * float(t['R_ort']):.2f} |")
    L += ["", "| kol | tam kazanç (puan) | " + " | ".join(f"{m}-maskeli kazanç [GA] (oran)" for m in MASKE) + " |",
          "|---|---|" + "---|" * len(MASKE)]
    for M, G in META_ESLEK:
        t = bul(madde="8", ad=f"{M}(tam)-{G}")[0]
        h = []
        for m in MASKE:
            r = bul(madde="8", ad=f"{M}({m}-maskeli)-{G}")[0]
            o = bul(madde="8", ad=f"{M} {m}-maskeli oran")[0]
            h.append(f"{pp(r['delta'])} {ga(r)} ({float(o['delta']):.2f})")
        L.append(f"| {M} − {G} | {pp(t['delta'])} {ga(t)} | " + " | ".join(h) + " |")
    L += ["", "Maskelemenin maliyeti (tam − maskeli) ve H09@K(tümü-maskeli) − (B384+pLA):", ""] + \
         fark_tab([r for r in bul(madde="8") if "(tam)-" in r["ad"] and "maskeli" in r["ad"] or r["ad"].startswith("H09K(meta")]) + [""]
    yol.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
