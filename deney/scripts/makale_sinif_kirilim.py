#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
makale_sinif_kirilim.py — 8 K5 kolu x s0-s2 icin sinif kirilimi (TEST ve VAL). (makale icin sonradan eklendi — deney-gelistirici)
KESIF — sonradan, on-kayitsiz, karar uretmez. Egitim/yeniden cikarim yok; yalniz kayitli test_pred.csv / val_pred.csv + metrics.json.

Her kol, her seed: 7x7 karisiklik matrisi (satir = gercek, sutun = tahmin; tahmin = kayitli tahmin_idx = argmax p).
  recall_c = CM[c,c]/n_c  (metrics.json *_recall_<C> ile capraz denetim)
  auc_c    = metrics.json (test: test_auc_<C>; val: alt_grup.auc_<C>; tam hassasiyetli olasiliktan) — pred'den (6 ondalik)
             sklearn roc_auc_score ile yeniden hesaplanip |fark| raporlanir
  azinlik->NV kacis (hata_kirilim.py:174-176 / hata-analizi.md §1 "NV cekimi" tanimi):
             nv_kacis_puan = sum_{c != NV} CM[c,NV]/n_c / 7 * 100   (BAcc puani; BAcc kaybinin ->NV sutununa dusen kismi)
             nv_kacis_orani[c] = CM[c,NV]/n_c  (c != NV; satir-normalize)
             nv_kacis_payi = nv_kacis_puan / ((1 - BAcc) * 100)
  tahmin_orani[c] = mean(t == c)
Kol ozeti: seed ortalamasi +- std (ddof=1). Karisiklik: kol-ortalama SATIR-NORMALIZE matris (seed basina CM[c,:]/n_c, sonra ortalama).

Ciktilar (sonuclar/):
  makale-test-sinif-kirilim.csv, makale-test-karisiklik.csv, makale-val-sinif-kirilim.csv, makale-val-karisiklik.csv,
  makale-sinif-kirilim.meta.json (kod koken damgasi + denetimler)
Kullanim (DWS kokunden): python scripts/makale_sinif_kirilim.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import makale_ortak as O  # noqa: E402


def kosum_ozet(y, k, bolum):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    K = len(O.SINIF)
    t, P, m = k["t"], k["P"], k["metrik"]
    CM = np.zeros((K, K), dtype=np.int64)
    np.add.at(CM, (y, t), 1)
    n_c = CM.sum(1)
    rec = np.diag(CM) / n_c
    pre = "test_" if bolum == "test" else "val_"
    rec_m = np.array([float(m[f"{pre}recall_{s}"]) for s in O.SINIF])
    if bolum == "test":
        auc_m = np.array([float(m[f"test_auc_{s}"]) for s in O.SINIF])
    else:
        auc_m = np.array([float(m["alt_grup"][f"auc_{s}"]) for s in O.SINIF])
    auc_pred = np.array([roc_auc_score((y == c).astype(int), P[:, c]) for c in range(K)])
    b = O.bacc(y, t)
    nvk = np.array([CM[c, O.NV] / n_c[c] if c != O.NV else np.nan for c in range(K)])
    nv_puan = float(np.nansum(nvk) / K * 100)
    return {"CM": CM, "n_c": n_c, "recall": rec, "auc": auc_m, "bacc": b, "auc_makro": float(auc_m.mean()),
            "nv_kacis_orani": nvk, "nv_kacis_puan": nv_puan, "bacc_kaybi_puan": (1 - b) * 100,
            "nv_kacis_payi": nv_puan / ((1 - b) * 100), "tahmin_orani": np.array([(t == c).mean() for c in range(K)]),
            "argmax_uyum": int((P.argmax(1) == t).sum()), "n": len(y),
            "d_recall_metrics": float(np.max(np.abs(rec - rec_m))), "d_auc_pred": float(np.max(np.abs(auc_pred - auc_m))),
            "d_bacc_metrics": abs(b - float(m[f"{pre}bacc"]))}


def isle(bolum):
    import numpy as np
    kay, ids, y = O.kayitlar(bolum)
    oz = {(k["kol"], k["seed"]): kosum_ozet(y, k, bolum) for k in kay}
    satir, kar, den = [], [], []
    for (kol, s), o in oz.items():
        den.append({"kol": kol, "seed": s, "d_recall_metrics": o["d_recall_metrics"], "d_auc_pred_vs_metrics": o["d_auc_pred"],
                    "d_bacc_metrics": o["d_bacc_metrics"], "argmax_p_eq_tahmin": f"{o['argmax_uyum']}/{o['n']}"})
    destek = oz[(O.KOL_SIRA[0], "0")]["n_c"]

    def ekle(kol, metrik, sinif, vals, dst):
        v = np.array(vals, dtype=float)
        satir.append({"bolum": bolum, "kol": kol, "metrik": metrik, "sinif": sinif, "ort": O.f6(float(v.mean())),
                      "std": O.f6(float(v.std(ddof=1))), "n_seed": len(v),
                      **{f"s{i}": O.f6(float(x)) for i, x in enumerate(v)}, "destek": dst, "etiket": O.ETIKET})

    for kol in O.KOL_SIRA:
        os_ = [oz[(kol, s)] for s in O.S3]
        ekle(kol, "bacc", "tum", [o["bacc"] for o in os_], int(destek.sum()))
        ekle(kol, "auc_makro", "tum", [o["auc_makro"] for o in os_], int(destek.sum()))
        for c, sn in enumerate(O.SINIF):
            ekle(kol, "recall", sn, [o["recall"][c] for o in os_], int(destek[c]))
        for c, sn in enumerate(O.SINIF):
            ekle(kol, "auc", sn, [o["auc"][c] for o in os_], int(destek[c]))
        ekle(kol, "nv_kacis_puan", "azinlik->NV", [o["nv_kacis_puan"] for o in os_], int(destek.sum() - destek[O.NV]))
        ekle(kol, "bacc_kaybi_puan", "tum", [o["bacc_kaybi_puan"] for o in os_], int(destek.sum()))
        ekle(kol, "nv_kacis_payi", "azinlik->NV/kayip", [o["nv_kacis_payi"] for o in os_], int(destek.sum()))
        for c, sn in enumerate(O.SINIF):
            if c != O.NV:
                ekle(kol, "nv_kacis_orani", f"{sn}->NV", [o["nv_kacis_orani"][c] for o in os_], int(destek[c]))
        for c, sn in enumerate(O.SINIF):
            ekle(kol, "tahmin_orani", sn, [o["tahmin_orani"][c] for o in os_], int(destek[c]))
        # karisiklik (satir-normalize, kol ortalamasi)
        R = np.stack([o["CM"] / o["n_c"][:, None] for o in os_])
        C = np.stack([o["CM"] for o in os_])
        for i, si in enumerate(O.SINIF):
            for j, sj in enumerate(O.SINIF):
                kar.append({"bolum": bolum, "kol": kol, "gercek": si, "tahmin": sj, "oran_ort": O.f6(float(R[:, i, j].mean())),
                            "oran_std": O.f6(float(R[:, i, j].std(ddof=1))), "sayim_ort": f"{C[:, i, j].mean():.4f}",
                            "n_gercek": int(destek[i]), "n_seed": len(os_), "etiket": O.ETIKET})
    girdi = [k["pred_yol"] for k in kay]
    return satir, kar, den, girdi, len(y)


def main():
    meta = {"denetim": {}, "girdiler": {}}
    yollar = []
    for bolum in ("test", "val"):
        satir, kar, den, girdi, n = isle(bolum)
        p1, p2 = O.SONUC / f"makale-{bolum}-sinif-kirilim.csv", O.SONUC / f"makale-{bolum}-karisiklik.csv"
        O.csv_yaz(p1, satir)
        O.csv_yaz(p2, kar)
        yollar += [p1, p2]
        meta["denetim"][bolum] = {"n_goruntu": n, "kosum": len(den),
                                  "max_d_recall_metrics": max(d["d_recall_metrics"] for d in den),
                                  "max_d_bacc_metrics": max(d["d_bacc_metrics"] for d in den),
                                  "max_d_auc_pred6ondalik_vs_metrics": max(d["d_auc_pred_vs_metrics"] for d in den),
                                  "argmax_p_eq_tahmin": [d["argmax_p_eq_tahmin"] for d in den], "kosum_bazinda": den}
        meta["girdiler"][bolum] = girdi
        print(f"[makale_sinif_kirilim] {bolum}: {len(den)} kosum, {n} goruntu; max|recall-metrics| "
              f"{meta['denetim'][bolum]['max_d_recall_metrics']:.2e}; max|AUC(pred 6 ond.)-metrics| "
              f"{meta['denetim'][bolum]['max_d_auc_pred6ondalik_vs_metrics']:.2e} -> {p1.name}, {p2.name}")
    mp = O.SONUC / "makale-sinif-kirilim.meta.json"
    d = O.damga(__file__, yollar, meta.pop("girdiler"), meta)
    mp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[makale_sinif_kirilim] damga -> {mp.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
