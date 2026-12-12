#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_hakem_ek2.py — hakem tur 2 kucuk ekleri (R2-4, R2-11, R2-13).
(makale icin sonradan eklendi — deney-gelistirici, 2026-12-04)  KESIF — sonradan, on-kayitsiz, karar uretmez.

Ayni kurallar: yalniz kayitli tahminler (test_pred.csv / val_pred.csv / metrics.json) ve onceki KESIF CSV'leri; test.csv / Task3_Test_*
ACILMAZ (makale_ortak audit kancasi); egitim / cikarim / test degerlendirmesi YOK. makale_hakem_ek.py DEGISTIRILMEDI (import edilir).

R2-4 simetrik pLA: LA ile egitilmis kollarin (K, H01, H05, H09@K) KENDI kayitli olasiliklarina ek onsel duzeltmesi
  yhat = argmax[log p - tau log pi], ayni tau izgarasi {0, 0.25, ..., 2.0}, ayni pi (train), ayni log tabani (5e-7).
  tau* YALNIZ val'den:
    "seed"  = her seed kendi val BAcc'ini maksimize eden tau'yu kullanir (3 ayri tau);
    "ortak" = uc seed'in val BAcc ORTALAMASINI maksimize eden TEK tau (tum seed'lere ayni tau uygulanir).
  Esitlik kurali (KOSUMDAN ONCE yazildi): rakip CE kollarinda (baseline256, B384) makale_hakem_ek ile ayni — |tau-1| en kucuk
  (CE icin varsayilan Bayes kurali tau=1), sonra kucuk tau; LA kollarinda |tau-0| en kucuk (LA egitimi icin varsayilan = ek duzeltme yok),
  sonra kucuk tau. Esitlik olursa meta.json'da sayilir. tau* = 0 secilirse "ek duzeltme secilmedi" diye acikca yazilir.
  Karsilastirmalar (ayni secim turu eslenir: ortak<->ortak, seed<->seed): (K+pLA tau*) - (b256+pLA tau*), (K+pLA tau*) - (B384+pLA tau*);
  bootstrap = k5_test_analiz.bootstrap (B=10 000, tohum 20261203, sinif-tabakali), tohum-t GA (n=3, df=2).
R2-11 H05 - K makro AUC tohum-t GA: makale-hakem-ek.csv madde 3 satirindan AKTARMA (yeni hesap degil).
R2-13 P1'in val'de pLA ile aciklanan payi = PH-kazanc-B384 (val) / P1 (val), makale-posthoc-la.csv'den (test karsiligi baglam).
Ciktilar: sonuclar/makale-hakem-ek2.csv, .md, .meta.json, .evidence.json (evidence aday kayitlari, HEK2-*)
Kullanim (DWS kokunden): python scripts/makale_hakem_ek2.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

HE = O.modul_yukle("makale_hakem_ek", Path(__file__).resolve().parent / "makale_hakem_ek.py")
PH = HE.PH
TAUS = HE.TAUS
LA_KOL = ["K", "H01", "H05", "H09@K"]
CE_KOL = ["baseline256", "B384"]
ETIKET_EV = "KESIF - sonradan, on-kayitsiz, karar uretmez (hakem tur 2)"
CSV_REL = "deney_workspace/3-4-isic2018-dengesizlik/sonuclar/makale-hakem-ek2.csv"


def tau_sec(d, varsayilan):
    en = max(d.values())
    aday = [t for t, v in d.items() if abs(v - en) < 1e-12]
    return sorted(aday, key=lambda t: (abs(t - varsayilan), t))[0], len(aday) > 1


def main():
    import numpy as np
    n_tr, log_pi, _ = PH.onsel()
    SON, DEN = [], {"esitlik": []}
    veri, secim = {}, {}
    for bolum in ("val", "test"):
        kay, ids, y = O.kayitlar(bolum)
        tah = {}
        for k in kay:
            tah[(k["kol"], k["seed"])] = k["t"]
            if k["kol"] in LA_KOL + CE_KOL:
                for tau in TAUS:
                    tah[(f"{k['kol']}+pLA@{tau:g}", k["seed"])] = HE.pla(k["P"], log_pi, tau)
                if int((tah[(f"{k['kol']}+pLA@0", k["seed"])] != k["t"]).sum()):
                    raise SystemExit(f"HATA: tau=0 != kayitli argmax {k['kol']} s{k['seed']}")
        veri[bolum] = (y, tah)
    # tau* (val)
    yv, tv = veri["val"]
    for kol in LA_KOL + CE_KOL:
        vb = {tau: [O.bacc(yv, tv[(f"{kol}+pLA@{tau:g}", s)]) for s in O.S3] for tau in TAUS}
        vs = 0.0 if kol in LA_KOL else 1.0
        sd, so = {}, None
        for i, s in enumerate(O.S3):
            sd[s], es = tau_sec({t: vb[t][i] for t in TAUS}, vs)
            if es:
                DEN["esitlik"].append(f"{kol} s{s}")
        so, es = tau_sec({t: float(np.mean(vb[t])) for t in TAUS}, vs)
        if es:
            DEN["esitlik"].append(f"{kol} ortak")
        secim[kol] = {"seed": sd, "ortak": so}
    # makale_hakem_ek ile ayni rakip secimi mi
    he_meta = O.oj(O.SONUC / "makale-hakem-ek.meta.json")["denetim"]["tau_secim_val"]
    for kol in CE_KOL:
        if he_meta[kol]["ortak"] != secim[kol]["ortak"] or {s: float(v) for s, v in he_meta[kol]["seed"].items()} != secim[kol]["seed"]:
            raise SystemExit(f"HATA: {kol} tau* makale_hakem_ek ile farkli")
    DEN["tau_secim_val"] = secim

    for bolum in ("val", "test"):
        y, tah = veri[bolum]
        for kol in LA_KOL + CE_KOL:
            for s in O.S3:
                tah[(f"{kol}+pLA@tau*seed", s)] = tah[(f"{kol}+pLA@{secim[kol]['seed'][s]:g}", s)]
                tah[(f"{kol}+pLA@tau*ortak", s)] = tah[(f"{kol}+pLA@{secim[kol]['ortak']:g}", s)]
        anahtar = sorted(tah)
        idx = {a: i for i, a in enumerate(anahtar)}
        boot = O.A.bootstrap(y, np.stack([tah[a] == y for a in anahtar]), O.A.B_VARS, O.A.TOHUM)
        tam = {a: O.bacc(y, tah[a]) for a in anahtar}

        def vals(ad):
            return [tam[(ad, s)] for s in O.S3]

        not_b = "" if bolum == "test" else "; VAL: tau* ayni veride secildi, iyimser"
        # tau taramasi (LA kollari)
        for kol in LA_KOL:
            for tau in TAUS:
                v = vals(f"{kol}+pLA@{tau:g}")
                SON.append(HE.satir(madde="R2-4", review="R2-4", bolum=bolum, ad="tau-tarama", V=f"{kol}+pLA tau={tau:g}",
                                    metrik="bacc", n_seed=3, V_ort=HE.f6(float(np.mean(v))), V_seed=HE.seedstr(v),
                                    **{"not": "tau=0 = kayitli argmax (ek duzeltme yok)" if tau == 0 else ("TEST: betimsel, tau SECILMEDI" if bolum == "test" else "")}))
        for kol in LA_KOL + CE_KOL:
            for tur in ("ortak", "seed"):
                ad = f"{kol}+pLA@tau*{tur}"
                v = vals(ad)
                ts = f"{secim[kol]['ortak']:g}" if tur == "ortak" else ";".join(f"{secim[kol]['seed'][s]:g}" for s in O.S3)
                sifir = (secim[kol]["ortak"] == 0) if tur == "ortak" else all(secim[kol]["seed"][s] == 0 for s in O.S3)
                SON.append(HE.satir(madde="R2-4", review="R2-4", bolum=bolum, ad=f"tau*-{tur}", V=ad, metrik="bacc", n_seed=3,
                                    V_ort=HE.f6(float(np.mean(v))), V_seed=HE.seedstr(v), R=f"{kol} (ham)",
                                    R_ort=HE.f6(float(np.mean(vals(kol)))), delta=HE.f6(float(np.mean(v) - np.mean(vals(kol)))),
                                    **{"not": f"tau* (val) = {ts}" + ("; tau*=0: EK DUZELTME SECILMEDI (= ham)" if sifir else "") + not_b}))
        for tur in ("ortak", "seed"):
            for R in ("baseline256", "B384"):
                V, Rr = f"K+pLA@tau*{tur}", f"{R}+pLA@tau*{tur}"
                bd = (boot[[idx[(V, s)] for s in O.S3]] - boot[[idx[(Rr, s)] for s in O.S3]]).mean(axis=0)
                SON.append(HE.fark_satiri("R2-4", "R2-4", bolum, f"(K+pLA tau*{tur})-({R}+pLA tau*{tur})", V, Rr, vals(V), vals(Rr), bd,
                                          not_=f"simetrik pLA; tau* K {secim['K'][tur] if tur == 'ortak' else secim['K']['seed']}, "
                                               f"{R} {secim[R][tur] if tur == 'ortak' else secim[R]['seed']}" + not_b))

    # R2-11 aktarma
    he = list(csv.DictReader(open(O.SONUC / "makale-hakem-ek.csv", encoding="utf-8")))
    for i, r in enumerate(he):
        if r["madde"] == "3" and r["ad"] == "dAUC H05-K" and r["sinif"] == "makro":
            rr = dict(r)
            rr.update(madde="R2-11", review="R2-11", kaynak=f"sonuclar/makale-hakem-ek.csv satir {i + 2} (AKTARMA)",
                      **{"not": "makro AUC farki; tga95 = eslestirilmis t n=3 df=2; ga95 = goruntu bootstrap"})
            SON.append({a: rr.get(a, "") for a in HE.ALANLAR})
    # R2-13
    ph = {(r["bolum"], r["ad"]): r for r in csv.DictReader(open(O.SONUC / "makale-posthoc-la.csv", encoding="utf-8"))}
    for bolum in ("val", "test"):
        a, b = float(ph[(bolum, "PH-kazanc-B384")]["delta"]), float(ph[(bolum, "P1 (dogrulama)")]["delta"])
        SON.append(HE.satir(madde="R2-13", review="R2-13", bolum=bolum, ad="P1-pLA-aciklanan-pay", V="PH-kazanc-B384 delta",
                            R="P1 delta", metrik="oran", n_seed=3, V_ort=HE.f6(a), R_ort=HE.f6(b), delta=HE.f6(a / b),
                            kaynak="sonuclar/makale-posthoc-la.csv (PH-kazanc-B384, P1 (dogrulama))",
                            **{"not": "(B384+pLA tau=1 - B384) / (K - B384), seed ortalamalarindan; nokta orani, GA'siz"}))

    p_csv, p_md, p_meta, p_ev = (O.SONUC / f"makale-hakem-ek2{e}" for e in (".csv", ".md", ".meta.json", ".evidence.json"))
    O.csv_yaz(p_csv, SON, HE.ALANLAR)
    ev = kanit(SON)
    p_ev.write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    md_yaz(p_md, SON, secim, DEN)
    meta = O.damga(__file__, [p_csv, p_md, p_ev], "makale_ortak.kayitlar test+val (24+24 kosum)",
                   {"denetim": DEN, "makale_hakem_ek_sha256": O.sha256(Path(HE.__file__)), "tau_grid": TAUS})
    p_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[hakem-ek2] {len(SON)} satir, {len(ev)} evidence adayi; tau* {json.dumps(secim)}; esitlik {DEN['esitlik']}")
    return 0


def kanit(S):
    """HEK2-* evidence aday kayitlari (makale-hakem-ek2.csv satirlarina bagli)."""
    L = []

    def ekle(i, r, ad, metrik, alan, deger, birim, yazim, **ek):
        L.append({"id": f"HEK2-{ad}", "metrik": metrik, "yontem": f"{r['V']}" + (f" - {r['R']}" if r["R"] else ""),
                  "veri_seti": "ISIC2018-Task3", "bolum": r["bolum"], "deger": deger, "birim": birim, "yazim": yazim,
                  "n": int(r["n_seed"]) if r["n_seed"] else None, "kaynak": "yazilim", "kaynak_dosya": CSV_REL,
                  "kaynak_konum": f"satir {i + 2}, sutun {alan}", "atif": None, "etiket": ETIKET_EV, "durum": "gecerli",
                  "V": r["V"], "R": r["R"], "review": r["review"], "aciklama": r["not"], **ek})

    kisa = {"baseline256": "b256", "B384": "B384"}
    for i, r in enumerate(S):
        b = "T" if r["bolum"] == "test" else "V"
        if r["madde"] == "R2-4" and r["ad"].startswith("tau*-"):
            kol = r["V"].split("+pLA")[0].replace("@", "at")
            tur = r["ad"].split("-")[1]
            ekle(i, r, f"{b}-{kol}+pLA-taustar-{tur}-bacc", "bacc", "V_ort", round(100 * float(r["V_ort"]), 4), "%",
                 f"{100 * float(r['V_ort']):.2f}", tau_star=r["not"].split(";")[0].replace("tau* (val) = ", ""))
        elif r["madde"] == "R2-4" and r["ad"].startswith("(K+pLA"):
            tur = "ortak" if "ortak" in r["ad"] else "seed"
            R = kisa[r["R"].split("+pLA")[0]]
            base = f"{b}-K+pLA-{R}+pLA-{tur}"
            for alan, met in (("delta", "d_bacc"), ("ga95_alt", "d_bacc_ga95_alt"), ("ga95_ust", "d_bacc_ga95_ust"),
                              ("tga95_alt", "d_bacc_tohum_t_tga95_alt"), ("tga95_ust", "d_bacc_tohum_t_tga95_ust")):
                ekle(i, r, f"{base}-{alan}", met, alan, round(100 * float(r[alan]), 4), "puan", f"{100 * float(r[alan]):+.2f}",
                     ga_turu=("bootstrap" if alan.startswith("ga") else "tohum-t" if alan.startswith("tga") else None),
                     seed_farklari=[round(100 * float(x), 4) for x in r["delta_seed"].split(";")] if alan == "delta" else None)
            for alan in ("p_boot", "t_p"):
                ekle(i, r, f"{base}-{alan}", alan, alan, round(float(r[alan]), 4), "-", f"{float(r[alan]):.4f}")
        elif r["madde"] == "R2-11":
            for alan, met in (("delta", "d_auc_makro"), ("tga95_alt", "d_auc_makro_tohum_t_tga95_alt"),
                              ("tga95_ust", "d_auc_makro_tohum_t_tga95_ust"), ("t_p", "t_p")):
                ekle(i, r, f"{b}-dAUC-H05-K-makro-{alan}", met, alan, round(float(r[alan]), 6), "AUC" if alan != "t_p" else "-",
                     f"{float(r[alan]):+.4f}" if alan != "t_p" else f"{float(r[alan]):.3f}", ga_turu="tohum-t" if "tga" in alan else None)
        elif r["madde"] == "R2-13":
            ekle(i, r, f"{b}-P1-pLA-aciklanan-pay", "oran", "delta", round(float(r["delta"]), 4), "oran", f"{float(r['delta']):.2f}",
                 formul="PH-kazanc-B384 delta / P1 delta")
    for x in L:
        for k in [k for k, v in x.items() if v is None and k not in ("atif", "n")]:
            del x[k]
    return L


def md_yaz(yol, S, secim, DEN):
    import numpy as np  # noqa: F401
    pp = HE.pp
    L = ["# Hakem tur 2 ekleri (R2-4, R2-11, R2-13) — KEŞİF", "",
         f"**{O.ETIKET}.** Kayıtlı tahminlerin sonradan analizi; yeni eğitim/çıkarım/test değerlendirmesi yok. "
         "*`scripts/makale_hakem_ek2.py` (makale için sonradan eklendi — deney-gelistirici).*", "",
         "## τ* seçim tanımı (makale_hakem_ek ve bu betik için)", "",
         "Izgara τ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}; kural ŷ = argmax[log p − τ·log π], π = train sınıf oranları (aynı log π, "
         "log tabanı 5·10⁻⁷). τ* **yalnız iç doğrulamada (1 504)** seçilir; test'te seçim yapılmaz, val'den seçilen τ* aynen uygulanır "
         "(test'teki tam τ taraması yalnız betimsel duyarlılık tablosudur). İki seçim türü vardır: **seed başına** — her tohum kendi val "
         "BAcc'ını maksimize eden τ'yu kullanır (üç ayrı τ); **ortak** — üç tohumun val BAcc **ortalamasını** maksimize eden **tek** τ, "
         "üç tohuma da aynı τ uygulanır. Eşitlikte (koşumdan önce yazıldı) CE rakiplerinde (baseline256, B384) τ = 1'e (CE için Bayes "
         "varsayılanı), LA ile eğitilmiş kollarda (K, H01, H05, H09@K) τ = 0'a (ek düzeltme yok) en yakın, sonra küçük τ seçilir. "
         f"Bu koşumda eşitlik: {DEN['esitlik'] or 'yok'}. Kıyaslarda aynı tür eşlenir (ortak↔ortak, seed↔seed). Val'de τ* ile "
         "raporlanan BAcc seçimin yapıldığı veride ölçüldüğünden iyimserdir.", "",
         "## R2-4 Simetrik pLA — τ* (val)", "", "| kol | τ* ortak | τ* seed (s0/s1/s2) |", "|---|---:|---|"]
    for kol, v in secim.items():
        L.append(f"| {kol} | {v['ortak']:g}{' (ek düzeltme SEÇİLMEDİ)' if v['ortak'] == 0 else ''} | "
                 + " / ".join(f"{v['seed'][s]:g}" for s in O.S3) + " |")
    L += ["", "| bölüm | kol | " + " | ".join(f"τ={t:g}" for t in TAUS) + " |", "|---|---|" + "---:|" * len(TAUS)]
    for b in ("val", "test"):
        v = {r["V"]: r for r in S if r["madde"] == "R2-4" and r["ad"] == "tau-tarama" and r["bolum"] == b}
        for kol in LA_KOL:
            L.append(f"| {b} | {kol} | " + " | ".join(f"{100 * float(v[f'{kol}+pLA tau={t:g}']['V_ort']):.2f}" for t in TAUS) + " |")
    L += ["", "| bölüm | kol @ τ* | BAcc | ham BAcc | Δ (puan) | not |", "|---|---|---:|---:|---:|---|"]
    for r in S:
        if r["madde"] == "R2-4" and r["ad"].startswith("tau*-"):
            L.append(f"| {r['bolum']} | {r['V']} | {100 * float(r['V_ort']):.2f} | {100 * float(r['R_ort']):.2f} | {pp(r['delta'])} | {r['not']} |")
    L += ["", "| bölüm | kıyas | V | R | Δ | seed Δ | %95 GA bootstrap | p_boot | %95 GA tohum-t | t p |", "|---|---|---:|---:|---:|---|---|---:|---|---:|"]
    for r in S:
        if r["madde"] == "R2-4" and r["ad"].startswith("(K+pLA"):
            L.append(f"| {r['bolum']} | {r['ad']} | {100 * float(r['V_ort']):.2f} | {100 * float(r['R_ort']):.2f} | **{pp(r['delta'])}** | "
                     + " / ".join(f"{100 * float(x):+.2f}" for x in r["delta_seed"].split(";"))
                     + f" | [{pp(r['ga95_alt'])}, {pp(r['ga95_ust'])}] | {float(r['p_boot']):.4f} | [{pp(r['tga95_alt'])}, {pp(r['tga95_ust'])}] | {float(r['t_p']):.3f} |")
    L += ["", "## R2-11 H05 − K makro AUC (aktarma: makale-hakem-ek.csv)", ""]
    for r in S:
        if r["madde"] == "R2-11":
            L.append(f"- {r['bolum']}: ΔAUC **{float(r['delta']):+.4f}**, bootstrap GA [{float(r['ga95_alt']):+.4f}, {float(r['ga95_ust']):+.4f}] "
                     f"(p {float(r['p_boot']):.4f}), **tohum-t GA [{float(r['tga95_alt']):+.4f}, {float(r['tga95_ust']):+.4f}]** (t p {float(r['t_p']):.3f}); "
                     f"seed Δ {r['delta_seed']}")
    L += ["", "## R2-13 P1'in pLA ile açıklanan payı", ""]
    for r in S:
        if r["madde"] == "R2-13":
            L.append(f"- {r['bolum']}: PH-kazanc-B384 {pp(r['V_ort'])} / P1 {pp(r['R_ort'])} = **{float(r['delta']):.3f}** (nokta oranı, GA'sız)")
    yol.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
