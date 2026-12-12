#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_posthoc_la.py — Egitimsiz post-hoc logit ayari (Menon ve ark. 2021, tau = 1) referans satiri, TEST ve VAL.
(makale icin sonradan eklendi — deney-gelistirici)  KESIF — sonradan, on-kayitsiz, karar uretmez.

Kural:  yhat = argmax_j [ log p_j - tau * log pi_j ],  tau = 1 (sabit, taranmadi).
  pi_c = n_c / sum n,  n_c = train.csv satirlarinda label_idx == c sayimi — rakip_kos.py:431 (sinif_sayilari) ile AYNI hesap,
  h01-la-kayip/kos.py:44-50 (log, float64). Kayip_meta.json'daki log_pi ile esitlik denetlenir.
  Isaret: egitim-zamani LA kaybi CE(z + tau log pi) kullanir ve cikarimda ham z'ye bakar; bunun egitimsiz karsiligi
  argmax(z - tau log pi)'dir (Menon 2021 post-hoc kurali; hata-analizi.md §3a ile ayni). Kayitli pred dosyalarinda yalniz
  p = softmax(z) var: log p_j = z_j - logsumexp(z) ve logsumexp satir sabiti oldugundan argmax(log p - log pi) = argmax(z - log pi)
  (softmax kaymaya degismez). p 6 ondalikla kayitli: log icin taban 5e-7 (ana) ve 1e-9 (denetim); ayrica her ornekte p'nin
  +-5e-7 yuvarlama araliginda kararin degisip degisemeyecegi (en kotu durum) sayilir.
Uygulanan kollar: baseline256, B384 (s0-s2).
Karsilastirmalar (seed-eslestirilmis, s0-s2): H01 - (baseline256+postLA), K - (B384+postLA); baglam satirlari:
  (baseline256+postLA) - baseline256, (B384+postLA) - B384, H01 - baseline256 (=I-LA), K - B384 (=P1; dogrulama: k5-test-karsilastirma.csv
  ile birebir esit olmali).
Istatistik: k5_test_analiz.py'nin bootstrap() ve p_iki() fonksiyonlari IMPORT edilerek (kopya degil): sinif-tabakali goruntu-duzeyi
  eslestirilmis bootstrap B = 10 000, numpy.random.default_rng(20261203), 500'luk parcalar; Delta* = seed ortalamasi; %95 GA = 2.5/97.5
  yuzdelik; iki yanli p. Duzeltmesiz (Holm yok). VAL'de ayni fonksiyon/ayni tohum val etiketleriyle.
Ciktilar: sonuclar/makale-posthoc-la.csv (karsilastirmalar), makale-posthoc-la-kosum.csv (kosum basina), makale-posthoc-la.md,
  makale-posthoc-la.meta.json
Kullanim (DWS kokunden): python scripts/makale_posthoc_la.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402

TAU = 1.0
TABAN, TABAN2, YUV = 5e-7, 1e-9, 5e-7
POST = ["baseline256", "B384", "B384-meta"]  # B384-meta: sef ek talebi (2026-12-04), ayni madde 2
KARS = [  # (ad, V, R, etiket)
    ("PH-LA", "H01", "baseline256+postLA", "egitim-zamani LA vs egitimsiz post-hoc LA (256 onbellek)"),
    ("PH-K", "K", "B384+postLA", "K vs egitimsiz post-hoc LA'li adil rakip (384 onbellek)"),
    ("PH-kazanc-b256", "baseline256+postLA", "baseline256", "post-hoc LA'nin ham rakibe katkisi"),
    ("PH-kazanc-B384", "B384+postLA", "B384", "post-hoc LA'nin B384'e katkisi"),
    ("I-LA (baglam)", "H01", "baseline256", "egitim-zamani LA (k5-test-karsilastirma I-LA ile ayni olmali)"),
    ("P1 (dogrulama)", "K", "B384", "k5-test-karsilastirma P1 ile birebir ayni olmali"),
    # metadata kollari (sef ek talebi; ayni KESIF etiketi / ayni bootstrap)
    ("PH-H09K", "H09@K", "B384-meta+postLA", "LA+metadata egitilmis vs egitimsiz post-hoc LA'li metadata'li rakip"),
    ("PH-kazanc-B384meta", "B384-meta+postLA", "B384-meta", "post-hoc LA'nin B384-meta'ya katkisi"),
    ("PH-meta-ustu", "H09@K", "B384+postLA", "LA+metadata egitilmis vs egitimsiz post-hoc LA'li goruntu-tek rakip"),
]


def onsel():
    import numpy as np
    with open(O.WS / "data" / "splits" / "train.csv", encoding="utf-8", newline="") as f:
        tr = list(csv.DictReader(f))
    n = np.array([sum(1 for r in tr if int(r["label_idx"]) == k) for k in range(len(O.SINIF))], dtype=np.float64)
    log_pi = np.log(n / n.sum())
    # kayip_meta.json (H01 s0) ile denetim
    km = O.oj(O.RUNS / "20261202-115232_h01-la-kayip_s0" / "kayip_meta.json")
    d = max(abs(log_pi[i] - km["log_pi"][s]) for i, s in enumerate(O.SINIF))
    if d > 1e-12 or [int(km["sinif_sayilari"][s]) for s in O.SINIF] != [int(x) for x in n]:
        raise SystemExit(f"HATA: pi train.csv'den H01 kayip_meta ile ayni degil (max|d log pi| {d})")
    return n, log_pi, d


def postla(P, log_pi, taban):
    import numpy as np
    return (np.log(np.clip(P, taban, None)) - TAU * log_pi[None, :]).argmax(1)


def kararsiz_say(P, log_pi):
    """p'nin +-YUV yuvarlama araliginda en kotu durumda karari degisebilecek ornek sayisi."""
    import numpy as np
    s = np.log(np.clip(P, TABAN, None)) - log_pi[None, :]
    j = s.argmax(1)
    alt = np.log(np.clip(P[np.arange(len(P)), j] - YUV, TABAN, None)) - log_pi[j]
    ust = np.log(np.clip(P + YUV, TABAN, None)) - log_pi[None, :]
    ust[np.arange(len(P)), j] = -np.inf
    return int((ust.max(1) >= alt).sum())


def meta_mod_denetim(bolum, kay, y):
    """B384-meta / H09@K: tahmin dosyasi TAM metadata modundan mi? test: test_pred.csv = mod 'tam' (k5_test_degerlendir.py:496),
    BAcc = metrics test_bacc (tam) ve != test_bacc_meta_maskeli; val: val_pred.csv BAcc = metrics val_bacc (egitim sonu tam mod)."""
    out = {}
    for k in kay:
        if k["kol"] not in ("B384-meta", "H09@K"):
            continue
        b = O.bacc(y, k["t"])
        m = k["metrik"]
        d = {"pred": k["pred_yol"], "bacc_pred": b}
        if bolum == "test":
            dc = O.oj(O.WS / Path(k["pred_yol"]).parent / "degerlendirme_config.json")
            d.update({"maske_modlari": dc.get("maske_modlari"), "metadata": bool(dc.get("metadata")),
                      "bacc_metrics_tam": m.get("test_bacc"), "bacc_metrics_meta_maskeli": m.get("test_bacc_meta_maskeli"),
                      "tam_mod_ok": abs(b - float(m["test_bacc"])) < 1e-9 and abs(b - float(m["test_bacc_meta_maskeli"])) > 1e-9})
        else:
            d.update({"bacc_metrics": m.get("val_bacc"), "tam_mod_ok": abs(b - float(m["val_bacc"])) < 1e-9})
        out[f"{k['kol']}/s{k['seed']}"] = d
    if not all(v["tam_mod_ok"] for v in out.values()):
        raise SystemExit(f"HATA: metadata'li kol tahmini tam-metadata modundan degil: {out}")
    return out


def isle(bolum, log_pi):
    import numpy as np
    from scipy import stats
    kay, ids, y = O.kayitlar(bolum)
    tahmin = {}  # (kol, seed) -> t
    satir_k = []
    denetim = {"max_abs_satir_toplami_eksi_1": 0.0, "argmax_p_ne_tahmin": 0, "taban_1e-9_farkli_karar": 0, "kararsiz_ornek": 0}
    for k in kay:
        tahmin[(k["kol"], k["seed"])] = k["t"]
        denetim["max_abs_satir_toplami_eksi_1"] = max(denetim["max_abs_satir_toplami_eksi_1"],
                                                       float(np.max(np.abs(k["P"].sum(1) - 1))))
        denetim["argmax_p_ne_tahmin"] += int((k["P"].argmax(1) != k["t"]).sum())
        if k["kol"] in POST:
            t2 = postla(k["P"], log_pi, TABAN)
            t3 = postla(k["P"], log_pi, TABAN2)
            denetim["taban_1e-9_farkli_karar"] += int((t2 != t3).sum())
            ks = kararsiz_say(k["P"], log_pi)
            denetim["kararsiz_ornek"] += ks
            tahmin[(k["kol"] + "+postLA", k["seed"])] = t2
            for ad, t in ((k["kol"], k["t"]), (k["kol"] + "+postLA", t2)):
                rec = [float(np.mean(t[y == c] == c)) for c in range(len(O.SINIF))]
                satir_k.append({"bolum": bolum, "kol": ad, "seed": k["seed"], "kaynak": k["kaynak"], "pred": k["pred_yol"],
                                "bacc": O.f6(O.bacc(y, t)), "acc": O.f6(float((t == y).mean())),
                                "degisen_tahmin_orani": O.f6(float((t != k["t"]).mean())),
                                "nv_tahmin_orani": O.f6(float((t == O.NV).mean())),
                                **{f"recall_{s}": O.f6(r) for s, r in zip(O.SINIF, rec)},
                                "kararsiz_ornek_yuvarlama": ks if ad.endswith("+postLA") else "", "etiket": O.ETIKET})
    anahtar = sorted(tahmin)
    idx = {a: i for i, a in enumerate(anahtar)}
    dogru = np.stack([tahmin[a] == y for a in anahtar])
    boot = O.A.bootstrap(y, dogru, O.A.B_VARS, O.A.TOHUM)  # k5_test_analiz ile ayni fonksiyon / ayni ayar
    tam = np.array([O.bacc(y, tahmin[a]) for a in anahtar])
    sonuc = []
    for ad, V, R, et in KARS:
        iv, ir = [idx[(V, s)] for s in O.S3], [idx[(R, s)] for s in O.S3]
        ds = tam[iv] - tam[ir]
        dstar = (boot[iv] - boot[ir]).mean(axis=0)
        sonuc.append({"bolum": bolum, "ad": ad, "V": V, "R": R, "n": 3, "seedler": "0,1,2",
                      "bacc_V_ort": O.f6(float(tam[iv].mean())), "bacc_V_std": O.f6(float(tam[iv].std(ddof=1))),
                      "bacc_R_ort": O.f6(float(tam[ir].mean())), "bacc_R_std": O.f6(float(tam[ir].std(ddof=1))),
                      "delta": O.f6(float(ds.mean())), "delta_seed": ";".join(f"{x:+.4f}" for x in ds),
                      "std": O.f6(float(ds.std(ddof=1))), "t_p": O.f6(float(stats.ttest_rel(tam[iv], tam[ir]).pvalue)),
                      "ga95_alt": O.f6(float(np.percentile(dstar, 2.5))), "ga95_ust": O.f6(float(np.percentile(dstar, 97.5))),
                      "p_boot": O.f6(O.A.p_iki(dstar)), "B": O.A.B_VARS, "tohum": O.A.TOHUM, "aciklama": et, "etiket": O.ETIKET})
    denetim["metadata_modu"] = meta_mod_denetim(bolum, kay, y)
    return sonuc, satir_k, denetim, [k["pred_yol"] for k in kay]


def main():
    n, log_pi, d_logpi = onsel()
    tum, tum_k, den, gir = [], [], {}, {}
    for bolum in ("test", "val"):
        s, sk, dn, g = isle(bolum, log_pi)
        tum += s
        tum_k += sk
        den[bolum], gir[bolum] = dn, g
    # dogrulama: P1 ve I-LA k5-test-karsilastirma.csv ile birebir
    ref = {r["ad"]: r for r in csv.DictReader(open(O.SONUC / "k5-test-karsilastirma.csv", encoding="utf-8"))}
    dogr = {}
    for ad, refad in (("P1 (dogrulama)", "P1"), ("I-LA (baglam)", "I-LA")):
        r = next(x for x in tum if x["bolum"] == "test" and x["ad"] == ad)
        dogr[refad] = {a: {"bu": float(r[a]), "k5": float(ref[refad][a]), "fark": abs(float(r[a]) - float(ref[refad][a]))}
                       for a in ("delta", "ga95_alt", "ga95_ust", "p_boot")}
    ok = all(v["fark"] < 5e-6 for x in dogr.values() for v in x.values())  # f6 yuvarlamasi payi
    p_csv, p_k, p_md = O.SONUC / "makale-posthoc-la.csv", O.SONUC / "makale-posthoc-la-kosum.csv", O.SONUC / "makale-posthoc-la.md"
    O.csv_yaz(p_csv, tum)
    O.csv_yaz(p_k, tum_k)

    def satir(r):
        return (f"| {r['ad']} | {r['V']} − {r['R']} | {100 * float(r['bacc_V_ort']):.2f} | {100 * float(r['bacc_R_ort']):.2f} | "
                f"**{100 * float(r['delta']):+.2f}** | {r['delta_seed']} | [{100 * float(r['ga95_alt']):+.2f}, "
                f"{100 * float(r['ga95_ust']):+.2f}] | {float(r['p_boot']):.4f} | {float(r['t_p']):.3f} |")
    L = ["# Post-hoc logit ayarı (eğitimsiz, τ = 1) — KEŞİF satırı", "",
         f"**{O.ETIKET}.** Test kilidi 2026-12-04'te bir kez açıldı; bu tablo o açılışta kaydedilmiş `test_pred.csv` olasılıklarının "
         "sonradan analizidir (yeni test değerlendirmesi / ikinci açılış değildir). Sonuçlar K5 kararını değiştirmez; Holm düzeltmesi yok.", "",
         "*`scripts/makale_posthoc_la.py` (makale için sonradan eklendi — deney-gelistirici) · bootstrap `k5_test_analiz.bootstrap` import "
         f"(B={O.A.B_VARS}, tohum {O.A.TOHUM}, 500'lük parça, sınıf-tabakalı; aynı indeks kümeleri) · seed-eşleştirilmiş s0–s2*", "",
         "**Kural:** ŷ = argmax_j [log p_j − τ·log π_j], τ = 1; π = train.csv `label_idx` sayımları "
         f"({', '.join(f'{s} {int(c)}' for s, c in zip(O.SINIF, n))}; `rakip_kos.py:431` ile aynı; H01 `kayip_meta.json` log π ile "
         f"max |fark| {d_logpi:.1e}).", "",
         "**Eşdeğerlik:** pred dosyaları yalnız p = softmax(z) içerir. log p_j = z_j − logsumexp(z) ve logsumexp satır sabiti olduğundan "
         "argmax(log p − log π) = argmax(z − log π) (softmax kaymaya değişmez). İşaret Menon 2021 post-hoc kuralıdır (**eksi**): eğitimde "
         "CE(z + log π) kullanan LA kaybının (H01/K) eğitimsiz karşılığı çıkarımda log π'yi çıkarmaktır (`hata-analizi.md` §3a ile aynı). "
         "Sayısal denetimler (test / val): satır toplamı max |Σp − 1| = "
         f"{den['test']['max_abs_satir_toplami_eksi_1']:.1e} / {den['val']['max_abs_satir_toplami_eksi_1']:.1e}; argmax p ≠ kayıtlı tahmin: "
         f"{den['test']['argmax_p_ne_tahmin']} / {den['val']['argmax_p_ne_tahmin']} örnek (tüm 24 koşum); log tabanı 5e-7 vs 1e-9 farklı karar: "
         f"{den['test']['taban_1e-9_farkli_karar']} / {den['val']['taban_1e-9_farkli_karar']}; 6-ondalık yuvarlamanın (±5e-7) en kötü durumda "
         f"değiştirebileceği post-hoc karar: {den['test']['kararsiz_ornek']} / {den['val']['kararsiz_ornek']} örnek "
         f"({3 * len(POST)} post-hoc koşum toplamı).", "",
         "**Metadata kolları (şef ek talebi, aynı madde 2):** B384-meta'ya da aynı train önseliyle (aynı log π) post-hoc LA uygulandı. "
         "B384-meta ve H09@K tahmin dosyaları da `rakip_kos.tahmin_et` → softmax **olasılık** tutar (logit değil). Kullanılan dosyalar "
         "**tam metadata** modudur: test `test_pred.csv` = `k5_test_degerlendir.py:496` mod `tam` (maskeli modlar ayrı "
         "`test_pred_*_maskeli.csv`); denetim: pred'den BAcc = `metrics.test_bacc` (tam) ve ≠ `test_bacc_meta_maskeli`; val "
         "`val_pred.csv` = eğitim sonu değerlendirmesi (MetaVeriOnbellek değerlendirme dönüşümünde mod `tam`, `h09 kos.py:176`), "
         "pred'den BAcc = `metrics.val_bacc`. Tüm 12 metadata'lı koşumda (6 test + 6 val) "
         f"{'GEÇTİ' if all(v['tam_mod_ok'] for b in den.values() for v in b['metadata_modu'].values()) else 'KALDI'}.", ""]
    for bolum, bas in (("test", "## Test (1 512)"), ("val", "## İç val (1 504) — teşhis/bağlam")):
        L += [bas, "", "| ad | V − R | BAcc V (%) | BAcc R (%) | Δ (puan) | seed Δ | %95 GA | p_boot | t p |",
              "|---|---|---:|---:|---:|---|---|---:|---:|"]
        L += [satir(r) for r in tum if r["bolum"] == bolum]
        L.append("")
    L += ["## Doğrulama", "",
          f"- Bu betikte yeniden hesaplanan P1 (K − B384) ve I-LA (H01 − baseline256), `k5-test-karsilastirma.csv` ile "
          f"{'**birebir aynı**' if ok else '**FARKLI**'} (Δ, GA alt/üst, p_boot; max |fark| "
          f"{max(v['fark'] for x in dogr.values() for v in x.values()):.1e}) → bootstrap indeks kümeleri karar analiziyle aynı.",
          "- Val'de baseline256 + post-hoc LA, `hata-analizi.md` §3a teşhisiyle (0.7497 ± 0.0090) karşılaştırılmalı (kosum CSV'si).",
          "- Koşum başına satırlar: `sonuclar/makale-posthoc-la-kosum.csv`."]
    p_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    meta = O.damga(__file__, [p_csv, p_k, p_md], gir, {"tau": TAU, "taban": TABAN, "taban_denetim": TABAN2,
                   "sinif_sayilari_train": dict(zip(O.SINIF, [int(x) for x in n])), "log_pi": dict(zip(O.SINIF, log_pi.tolist())),
                   "denetim": den, "dogrulama_k5": dogr, "dogrulama_ok": ok})
    (O.SONUC / "makale-posthoc-la.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in tum:
        print(f"[posthoc] {r['bolum']:4s} {r['ad']:16s} {r['V']:>20s} - {r['R']:<20s} d {100 * float(r['delta']):+.2f} "
              f"[{100 * float(r['ga95_alt']):+.2f}, {100 * float(r['ga95_ust']):+.2f}] p {float(r['p_boot']):.4f}")
    print(f"[posthoc] denetim {json.dumps({b: {a: v for a, v in d.items() if a != 'metadata_modu'} for b, d in den.items()})}")
    print(f"[posthoc] metadata tam-mod: {all(v['tam_mod_ok'] for b in den.values() for v in b['metadata_modu'].values())}")
    print(f"[posthoc] P1/I-LA k5 ile birebir: {ok}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
