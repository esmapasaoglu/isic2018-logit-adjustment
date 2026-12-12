# -*- coding: utf-8 -*-
"""K3.5 hata kirilimi (deney-tahlilci, mod 1).

Kullanim (WS kokunden):
  python scripts/hata_kirilim.py --varyant baseline --cikti sonuclar/hata-kirilim.csv

Yalniz runs/*_<varyant>_s*/ (val_pred.csv, gecmis.csv, metrics.json), data/splits/train.csv ve
data/splits/val.csv okunur. test.csv ve data/denetim/* OKUNMAZ (test kilidi, K5).
K5'te kazanan varyant icin ayni betik --varyant <ad> ile kosar ("once/sonra").

Cikti: uzun-format CSV (kirilim, grup, metrik, ort, std, n_seed, s0, s1, s2, destek) ve stdout ozeti.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

SINIF = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
K = len(SINIF)
NBIN = 15  # rakip_kos.py ile ayni ECE tanimi (15 esit genislikli kutu, en yuksek olasilik)


def ece_maxprob(p, y, nbin=NBIN):
    guven = p.max(1)
    dogru = (p.argmax(1) == y).astype(float)
    kenar = np.linspace(0, 1, nbin + 1)
    e = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        s = (guven > a) & (guven <= b)
        if s.any():
            e += s.mean() * abs(dogru[s].mean() - guven[s].mean())
    return e


def ece_sinif(p, y, c, nbin=NBIN):
    """Sinif-ici (one-vs-rest) ECE: p_c ile 1[y==c] arasindaki kutulu fark."""
    q = p[:, c]
    t = (y == c).astype(float)
    kenar = np.linspace(0, 1, nbin + 1)
    e = 0.0
    for i, (a, b) in enumerate(zip(kenar[:-1], kenar[1:])):
        s = (q >= a) & (q <= b) if i == 0 else (q > a) & (q <= b)
        if s.any():
            e += s.mean() * abs(t[s].mean() - q[s].mean())
    return e


def recall_vec(y, yhat):
    r = np.full(K, np.nan)
    for c in range(K):
        m = y == c
        if m.any():
            r[c] = (yhat[m] == c).mean()
    return r


def bacc(y, yhat):
    return np.nanmean(recall_vec(y, yhat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", default=".")
    ap.add_argument("--varyant", default="baseline")
    ap.add_argument("--cikti", default="sonuclar/hata-kirilim.csv")
    a = ap.parse_args()
    kok = a.kok

    kos = sorted(d for d in glob.glob(os.path.join(kok, "runs", f"*_{a.varyant}_s*"))
                 if re.search(rf"_{re.escape(a.varyant)}_s\d+$", d))
    if not kos:
        sys.exit("kosum yok")
    seedler = [d.rsplit("_s", 1)[1] for d in kos]
    print("kosumlar:", [os.path.basename(d) for d in kos])

    tr = pd.read_csv(os.path.join(kok, "data/splits/train.csv"))
    va = pd.read_csv(os.path.join(kok, "data/splits/val.csv"))
    prior = np.array([(tr.label == s).mean() for s in SINIF])
    ntr = np.array([(tr.label == s).sum() for s in SINIF])

    satir = []

    def ekle(kirilim, grup, metrik, degerler, destek=None):
        v = np.array(degerler, dtype=float)
        d = {"kirilim": kirilim, "grup": grup, "metrik": metrik,
             "ort": np.nanmean(v), "std": np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else np.nan,
             "n_seed": int(np.sum(~np.isnan(v))), "destek": destek}
        for s, x in zip(seedler, v):
            d[f"s{s}"] = x
        satir.append(d)

    P, Y, YH, MET, GEC = [], [], [], [], []
    for d in kos:
        vp = pd.read_csv(os.path.join(d, "val_pred.csv"))
        vp = va[["image_id"]].merge(vp, on="image_id", how="left", validate="1:1")
        assert vp.gercek_idx.notna().all() and len(vp) == len(va)
        assert (vp.gercek.values == va.label.values).all()
        p = vp[[f"p_{s}" for s in SINIF]].values.astype(float)
        P.append(p); Y.append(vp.gercek_idx.values.astype(int)); YH.append(vp.tahmin_idx.values.astype(int))
        MET.append(json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8")))
        GEC.append(pd.read_csv(os.path.join(d, "gecmis.csv")))
    y = Y[0]
    for yy in Y:
        assert (yy == y).all()
    # tahmin_idx == argmax kontrolu (dosya ici tutarlilik)
    for p, yh in zip(P, YH):
        print("argmax==tahmin_idx orani:", (p.argmax(1) == yh).mean())
    # yeniden hesaplanan BAcc == metrics.json
    for m, yh in zip(MET, YH):
        print("BAcc yeniden:", round(bacc(y, yh), 6), "metrics:", round(m["val_bacc"], 6))
    destek = np.bincount(y, minlength=K)

    # 0) genel
    ekle("genel", "tum", "bacc", [bacc(y, yh) for yh in YH], len(y))
    ekle("genel", "tum", "acc", [(yh == y).mean() for yh in YH], len(y))
    ekle("genel", "tum", "auc_makro", [m["val_auc_makro"] for m in MET], len(y))
    ekle("genel", "tum", "ece_15kutu", [ece_maxprob(p, y) for p in P], len(y))
    ekle("genel", "tum", "ece_metrics_json", [m["val_ece"] for m in MET], len(y))
    ekle("genel", "tum", "nll", [m["val_nll"] for m in MET], len(y))
    ekle("genel", "tum", "ort_max_guven", [p.max(1).mean() for p in P], len(y))
    # guven histogrami (5 kutu): oran ve isabet
    for a_, b_ in ((0, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.0001)):
        ekle("guven_hist", f"({a_},{min(b_,1)}]", "oran",
             [((p.max(1) > a_) & (p.max(1) <= b_)).mean() for p in P], len(y))
        ekle("guven_hist", f"({a_},{min(b_,1)}]", "isabet",
             [(yh[(p.max(1) > a_) & (p.max(1) <= b_)] == y[(p.max(1) > a_) & (p.max(1) <= b_)]).mean()
              for p, yh in zip(P, YH)], len(y))
        ekle("guven_hist", f"({a_},{min(b_,1)}]", "ort_guven",
             [p.max(1)[(p.max(1) > a_) & (p.max(1) <= b_)].mean() for p in P], len(y))

    # 1) sinif basina
    CM = []
    for yh in YH:
        cm = np.zeros((K, K))
        np.add.at(cm, (y, yh), 1)
        CM.append(cm)
    CM = np.array(CM)
    for c, s in enumerate(SINIF):
        rec = CM[:, c, c] / CM[:, c, :].sum(1)
        pre = CM[:, c, c] / np.maximum(CM[:, :, c].sum(1), 1)
        f1 = 2 * rec * pre / np.maximum(rec + pre, 1e-12)
        ekle("sinif", s, "recall", rec, int(destek[c]))
        ekle("sinif", s, "precision", pre, int(destek[c]))
        ekle("sinif", s, "f1", f1, int(destek[c]))
        ekle("sinif", s, "bacc_kaybi_puan", (1 - rec) / K * 100, int(destek[c]))
        ekle("sinif", s, "auc_ovr", [m["alt_grup"][f"auc_{s}"] for m in MET], int(destek[c]))
        ekle("sinif", s, "ece_sinif_ovr", [ece_sinif(p, y, c) for p in P], int(destek[c]))
        ekle("sinif", s, "tahmin_orani", [(yh == c).mean() for yh in YH], int(destek[c]))
        ekle("sinif", s, "ort_olasilik", [p[:, c].mean() for p in P], int(destek[c]))
        ekle("sinif", s, "gercek_oran_val", [destek[c] / len(y)] * len(P), int(destek[c]))
        ekle("sinif", s, "train_oran", [prior[c]] * len(P), int(ntr[c]))
        # tahmin edilen sinifta guven vs isabet
        g, i_ = [], []
        for p, yh in zip(P, YH):
            m = yh == c
            g.append(p[m, c].mean() if m.any() else np.nan)
            i_.append((y[m] == c).mean() if m.any() else np.nan)
        ekle("sinif", s, "tahminde_ort_guven", g, int(destek[c]))
        # dogru siniflananlarda / kacirilanlarda gercek sinif olasiligi
        ekle("sinif", s, "kacirilanlarda_p_gercek_medyan",
             [np.median(p[(y == c) & (yh != c), c]) if ((y == c) & (yh != c)).any() else np.nan
              for p, yh in zip(P, YH)], int(destek[c]))
    # karisiklik (sayim ve satir-normalize)
    for i, si in enumerate(SINIF):
        for j, sj in enumerate(SINIF):
            ekle("karisiklik_sayi", f"{si}->{sj}", "n", CM[:, i, j], int(destek[i]))
            ekle("karisiklik_oran", f"{si}->{sj}", "oran", CM[:, i, j] / destek[i], int(destek[i]))

    # 1b) BAcc kaybinin hedef (tahmin edilen) sutuna gore ayrismasi: sum_c CM[c,j]/n_c/K*100
    for j, sj in enumerate(SINIF):
        kay = [sum(CM[k, c, j] / destek[c] for c in range(K) if c != j) / K * 100 for k in range(len(P))]
        ekle("bacc_kaybi_hedef_sutun", f"->{sj}", "puan", kay)

    # 2) frekans - recall iliskisi
    from scipy.stats import spearmanr, pearsonr  # noqa
    rec_mat = np.array([[CM[k, c, c] / destek[c] for c in range(K)] for k in range(len(P))])
    ekle("frekans_recall", "spearman(log_ntrain,recall)", "rho",
         [spearmanr(np.log(ntr), r)[0] for r in rec_mat], K)
    ekle("frekans_recall", "pearson(log_ntrain,recall)", "r",
         [pearsonr(np.log(ntr), r)[0] for r in rec_mat], K)
    ekle("frekans_recall", "spearman(log_ntrain,auc)", "rho",
         [spearmanr(np.log(ntr), [m["alt_grup"][f"auc_{s}"] for s in SINIF])[0] for m in MET], K)
    ekle("frekans_recall", "spearman(log_ntrain,precision)", "rho",
         [spearmanr(np.log(ntr), [CM[k, c, c] / max(CM[k, :, c].sum(), 1) for c in range(K)])[0]
          for k in range(len(P))], K)
    azinlik = [SINIF.index(s) for s in ["BCC", "AKIEC", "DF", "VASC"]]
    ekle("frekans_recall", "ort_recall_<%6_train(BCC,AKIEC,DF,VASC)", "recall",
         rec_mat[:, azinlik].mean(1), int(ntr[azinlik].sum()))
    ekle("frekans_recall", "ort_recall_MEL+BKL(~%11)", "recall",
         rec_mat[:, [0, 4]].mean(1), int(ntr[[0, 4]].sum()))

    # 3) logit ayari (teshis; tau=1 sabit, secim yok)
    for taban in (5e-7, 1e-9):
        rs, accs, bs, recs, nd = [], [], [], [], []
        for p, yh in zip(P, YH):
            lp = np.log(np.clip(p, taban, None)) - np.log(prior)[None, :]
            yh2 = lp.argmax(1)
            bs.append(bacc(y, yh2)); accs.append((yh2 == y).mean()); recs.append(recall_vec(y, yh2))
            nd.append((yh2 != yh).mean())
        etk = f"logit_ayar_tau1_taban{taban:g}"
        ekle(etk, "tum", "bacc", bs, len(y))
        ekle(etk, "tum", "acc", accs, len(y))
        ekle(etk, "tum", "degisen_tahmin_orani", nd, len(y))
        recs = np.array(recs)
        for c, s in enumerate(SINIF):
            ekle(etk, s, "recall", recs[:, c], int(destek[c]))
        # tahmin dagilimi
    # ayar sonrasi tahmin orani (taban 5e-7)
    for c, s in enumerate(SINIF):
        ekle("logit_ayar_tau1_taban5e-07", s, "tahmin_orani",
             [((np.log(np.clip(p, 5e-7, None)) - np.log(prior)).argmax(1) == c).mean() for p in P],
             int(destek[c]))

    # 4) metadata kirilimi
    va2 = va.copy()
    yas = va2.age
    va2["yas_grubu"] = pd.cut(yas, [-1, 29, 44, 59, 74, 200],
                              labels=["<30", "30-44", "45-59", "60-74", "75+"]).astype(str)
    va2.loc[yas.isna(), "yas_grubu"] = "eksik"
    for kol in ["dx_type", "dataset", "localization", "yas_grubu", "sex"]:
        for g, idx in va2.groupby(kol).groups.items():
            ii = va2.index.get_indexer(idx)
            yy = y[ii]
            siniflar = np.unique(yy)
            ekle(f"meta_{kol}", str(g), "acc", [(yh[ii] == yy).mean() for yh in YH], len(ii))
            ekle(f"meta_{kol}", str(g), "bacc_mevcut_siniflar",
                 [bacc(yy, yh[ii]) for yh in YH], len(ii))
            ekle(f"meta_{kol}", str(g), "n_sinif", [len(siniflar)] * len(P), len(ii))
            ekle(f"meta_{kol}", str(g), "nv_orani", [(yy == 1).mean()] * len(P), len(ii))
            # sinif bilesimi duzeltilmis beklenen acc: grup bilesimi x genel sinif recall
            ort_rec = rec_mat  # seed x sinif
            ekle(f"meta_{kol}", str(g), "acc_beklenen_bilesimden",
                 [np.sum(np.bincount(yy, minlength=K) / len(yy) * r) for r in ort_rec], len(ii))
            for c, s in enumerate(SINIF):
                m = yy == c
                if m.sum() >= 5:
                    ekle(f"meta_{kol}_x_sinif", f"{g}|{s}", "recall",
                         [(yh[ii][m] == c).mean() for yh in YH], int(m.sum()))

    # 5) seed varyansi
    YHa = np.array(YH)
    ayni = (YHa == YHa[0]).all(0)
    ekle("seed", "tum", "3_seed_ayni_tahmin_orani", [ayni.mean()] * len(P), len(y))
    for c, s in enumerate(SINIF):
        m = y == c
        ekle("seed", s, "3_seed_ayni_tahmin_orani", [ayni[m].mean()] * len(P), int(m.sum()))
        ekle("seed", s, "recall_aralik_puan", [(rec_mat[:, c].max() - rec_mat[:, c].min()) * 100] * len(P),
             int(m.sum()))
        ekle("seed", s, "tek_ornek_recall_puan", [100 / m.sum()] * len(P), int(m.sum()))
    pens = np.mean(P, 0)
    ekle("seed", "olasilik_ortalamasi_3seed(teshis)", "bacc", [bacc(y, pens.argmax(1))] * len(P), len(y))

    # 6) egitim dinamigi
    for k, (g, m) in enumerate(zip(GEC, MET)):
        pass
    ekle("dinamik", "tum", "en_iyi_epoch", [m["en_iyi_epoch"] for m in MET])
    ekle("dinamik", "tum", "bacc_en_iyi", [g.val_bacc.max() for g in GEC])
    ekle("dinamik", "tum", "bacc_son_epoch", [g.val_bacc.iloc[-1] for g in GEC])
    ekle("dinamik", "tum", "bacc_son5_ort", [g.val_bacc.iloc[-5:].mean() for g in GEC])
    ekle("dinamik", "tum", "bacc_en_iyi_eksi_son5ort", [g.val_bacc.max() - g.val_bacc.iloc[-5:].mean() for g in GEC])
    ekle("dinamik", "tum", "bacc_epoch_arasi_mutlak_degisim_son10",
         [g.val_bacc.diff().abs().iloc[-10:].mean() for g in GEC])
    ekle("dinamik", "tum", "bacc_son10_std", [g.val_bacc.iloc[-10:].std() for g in GEC])
    ekle("dinamik", "tum", "val_nll_min_epoch", [int(g.epoch[g.val_nll.idxmin()]) for g in GEC])
    ekle("dinamik", "tum", "val_nll_min", [g.val_nll.min() for g in GEC])
    ekle("dinamik", "tum", "val_nll_son", [g.val_nll.iloc[-1] for g in GEC])
    ekle("dinamik", "tum", "train_loss_son", [g.train_loss.iloc[-1] for g in GEC])
    ekle("dinamik", "tum", "train_loss_ep10", [g.train_loss.iloc[9] for g in GEC])
    ekle("dinamik", "tum", "train_loss_son5_egim_epoch_basi",
         [np.polyfit(g.epoch.iloc[-5:], g.train_loss.iloc[-5:], 1)[0] for g in GEC])
    ekle("dinamik", "tum", "val_bacc_son5_egim_epoch_basi",
         [np.polyfit(g.epoch.iloc[-5:], g.val_bacc.iloc[-5:], 1)[0] for g in GEC])
    ekle("dinamik", "tum", "val_auc_son", [g.val_auc_makro.iloc[-1] for g in GEC])
    ekle("dinamik", "tum", "val_auc_max", [g.val_auc_makro.max() for g in GEC])
    for ep in (5, 10, 15, 20):
        ekle("dinamik_egri", f"epoch{ep}", "val_bacc", [g.val_bacc.iloc[ep - 1] for g in GEC])
        ekle("dinamik_egri", f"epoch{ep}", "train_loss", [g.train_loss.iloc[ep - 1] for g in GEC])
        ekle("dinamik_egri", f"epoch{ep}", "val_nll", [g.val_nll.iloc[ep - 1] for g in GEC])
    # train CE (artirmali) vs val NLL farki
    ekle("dinamik", "tum", "val_nll_son_eksi_train_loss_son",
         [g.val_nll.iloc[-1] - g.train_loss.iloc[-1] for g in GEC])

    # 7) lezyon tutarliligi
    les = va2.lesion_id.values
    vc = pd.Series(les).value_counts()
    coklu = vc[vc >= 2].index
    ekle("lezyon", "coklu_goruntulu_lezyon", "sayi", [len(coklu)] * len(P))
    mcok = np.isin(les, coklu)
    ekle("lezyon", "coklu_goruntulu_lezyon", "goruntu_sayisi", [mcok.sum()] * len(P))
    tut, karisik_dogru, ort_les_acc, img_acc_cok, img_acc_tek, ortp_acc = [], [], [], [], [], []
    for p, yh in zip(P, YH):
        df = pd.DataFrame({"l": les, "yh": yh, "y": y, "d": yh == y})
        gg = df[mcok].groupby("l")
        tut.append((gg.yh.nunique() == 1).mean())
        dm = gg.d.mean()
        karisik_dogru.append(((dm > 0) & (dm < 1)).mean())
        img_acc_cok.append(df[mcok].d.mean())
        img_acc_tek.append(df[~mcok].d.mean())
        # lezyon duzeyinde olasilik ortalamasi -> lezyon tahmini (teshis)
        pdf = pd.DataFrame(p); pdf["l"] = les
        lp = pdf[mcok].groupby("l").mean()
        ly = df[mcok].groupby("l").y.first().loc[lp.index].values
        ortp_acc.append((lp.values.argmax(1) == ly).mean())
        ort_les_acc.append(dm.mean())
    ekle("lezyon", "coklu", "tahmin_tutarli_lezyon_orani", tut, len(coklu))
    ekle("lezyon", "coklu", "kismen_dogru_lezyon_orani", karisik_dogru, len(coklu))
    ekle("lezyon", "coklu", "goruntu_acc", img_acc_cok, int(mcok.sum()))
    ekle("lezyon", "tek", "goruntu_acc", img_acc_tek, int((~mcok).sum()))
    ekle("lezyon", "coklu", "lezyon_ort_olasilik_acc(teshis)", ortp_acc, len(coklu))
    # sinif bazinda coklu vs tek goruntulu lezyon recall (bilesim karistiricisini ayirmak icin)
    for c, s in enumerate(SINIF):
        for etk, mm in (("coklu", mcok), ("tek", ~mcok)):
            m = (y == c) & mm
            if m.sum() >= 5:
                ekle("lezyon_x_sinif", f"{etk}|{s}", "recall", [(yh[m] == c).mean() for yh in YH], int(m.sum()))
    # sinif bazinda tutarlilik
    for c, s in enumerate(SINIF):
        ls_c = [l for l in coklu if (y[les == l][0] == c)]
        if len(ls_c) >= 3:
            tt = []
            for yh in YH:
                tt.append(np.mean([len(set(yh[les == l])) == 1 for l in ls_c]))
            ekle("lezyon_sinif", s, "tahmin_tutarli_lezyon_orani", tt, len(ls_c))

    out = pd.DataFrame(satir)
    cols = ["kirilim", "grup", "metrik", "ort", "std", "n_seed"] + [f"s{s}" for s in seedler] + ["destek"]
    out = out[cols]
    os.makedirs(os.path.dirname(os.path.join(kok, a.cikti)), exist_ok=True)
    out.to_csv(os.path.join(kok, a.cikti), index=False, float_format="%.6g", encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_rows", 2000, "display.max_columns", 20)
    print(out.drop(columns=["n_seed"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
