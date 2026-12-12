#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tur4_ikincil.py — K4 tur 4 (ebeveyn K = `h05-abl-a-onbellek384-img224`; yedek H05 `h05-cozunurluk-384`) ikincil analizleri
ve ON-KAYITLI kurallarin mekanik degerlendirmesi (tur3_ikincil.py / tur2_ikincil.py olcum fonksiyonlari modul olarak
kullanilir — kopya yok). Yeni egitim YOK. Karar ONERISI degil: kartlarin / SIRALAMA Tur 4'un kuralini betikle uygular;
nihai karar deney-tahlilci'nindir. Eksik kosumlara TOLERANSLI: referans/varyant yoksa ilgili satir "BEKLENIYOR/VERI YOK".

Okur (yalniz): runs/*/{gecmis.csv, val_pred.csv, config.json, .done, rakip_config.json, meta_config.json,
               metadata_degerlendirme.json, artirma_meta.json, bellek_meta.json} + data/splits/train.csv (pi)
               + sonuclar/tur4-metadata-tek.csv. test.csv ve test anahtarlarina DOKUNMAZ.

Bolumler (--bolum; varsayilan hepsi):
 [kapi]   ebeveyn kapisi (SIRALAMA Tur 4): (a) d_H01 = ort(H01 s3,s4) - 0.7570 > +0.010 -> YEDEK (H05); bilgi d_H05 =
          ort(H05 s3,s4) - 0.7717; (b) n=5 ort_{s=0..4}(K_s - H05_s) <= -0.005 -> YEDEK; ikisi gecerse ebeveyn K.
          Bilgi: ort(K s3,s4) - ort(K s0-s2) (oturum-arasi).
 [kart]   H09 h09-metadata-fuzyon, H10 h10-rrc-olcek-0255, H08b h08b-geometrik-ra-224 vs K (sabit 20261203-002821 / -005157 /
          -011449 _s0/1/2 + tur4a K s3,s4 -> UZAT'ta n=5); --yedek: h09-metadata-fuzyon-384 vs H05 (+ tur3b s3,s4).
          INCELE: db > 0.040 veya d5 > 0.040 veya dAUC_makro > +0.020 veya mutlak val_bacc > 0.84 veya (H09) metadata-tek
                  val BAcc > 0.60
          OLDUR : db <= +0.005 veya d5 <= 0 veya AUC COKUSU [(dAUC <= -0.010 ve k_AUC- >= ceil(2n/3)) veya dMEL <= -0.025]
                  veya on-ucus epoch_sure_ort orani > kart (H09 1.5, H10 1.5, H08b 2.0; ref ebeveyn-k-onucus, ayni kuyruk)
          TUT   : db >= +0.010 ve d5 >= +0.010 ve k >= ceil(2n/3) (INCELE ve AUC cokusu yoksa)
          UZAT  : diger (n<5); n>=5'te TUT degilse OLDUR.
          GECERSIZ / PROTOKOL HATASI: onbellek != 384; img != kart; lr sabit degil; H09 param != 4 089 987 / meta_config yasakli
            oznitelik / val yas-eksik > %2; H10 rrc_olcek != 0.255,1.0 ya da dizgede scale=(0.255, 1.0) yok; H08b RA islemleri
            != GEO; digerlerinde RandAugment ya da scale != 0.08.
          On-ucus sonucu tam kosumdan once de raporlanir ("ON-UCUS KAPISI": GECTI / OLDUR) -> tur4b kol secimi.
          Etiketler (karar degil): "temsil kazanci" (dAUC > 0, k_AUC+ >= ceil(2n/3), d_geri_ayar >= +0.010; K geri-ayar 0.7065);
            H09 "modalite tembelligi" (ort val_bacc_meta_maskeli < ort val_bacc_K - 0.030); H10 "M1 ile uyumlu"
            (ort(dRecall_AKIEC, dRecall_BCC) > 0 ve >= ceil(2n/3) seed, ve dAUC_AKIEC >= 0); H08b "renk-ipucu" (dMEL AUC isareti,
            H04 -0.81 / 3-3 ile yan yana). Bilgi: d_LA_ref (eski), d_LA_ref384 (V - posthoc LA(B384)), rakip satiri V - B384
            (BIRINCIL) ve V - baseline(256) (ikincil). Zorunlu ikincil: MEL recall / MEL->NV, DF recall / DF->NV, en iyi - son5.
          On-ucus oturum notu: |ort(ebeveyn-k-onucus) - 0.6740| > 0.030 -> SARI (karar degil).
 [adalet] baseline-onbellek384 (B384) vs baseline 256 (20261201-133702 / -135513 / -141326): saglik (img 224, loss ce,
          onbellek 384 / [512, 384], donusum dizgeleri ve split hash baseline ile ayni, tam sure orani in [1.0, 1.4],
          val_bacc in [0.62, 0.80] YESIL / 0.80-0.84 SARI / > 0.84 KIRMIZI / < 0.62 hata); d_o,rakip = ort(B384 - baseline):
          R1 >= +0.010 ve k >= ceil(2n/3); R2 <= +0.005; R3 diger. d_LA@384 = ort(K - B384); d_LA_ref384 = ort(K - LA_ref384)
          (LA_ref384 = B384 val_pred'ine post-hoc LA tau=1): >= +0.010 ve >= ceil(2n/3) seed -> "egitim-zamani katki (384)".
 [guc]    K n=5: d_kaynak5 = ort_{0..4}(K - H01): >= +0.010 ve k >= 4/5 -> "n=5'te tutarli"; +0.005 < d < +0.010 -> "kucuk etki";
          <= +0.005 -> "n=5'te dogrulanmadi"; >= +0.010 ve k < 4 -> "tanimsiz bant"; d_coz5 = ort(H05 - K), p (duzeltmesiz).
 [butce]  C = tur4* kuyruklarinin .done sure_sn toplami (saat; + --ek-saat); H08b tam: C + 1.65 + 0.8u <= 8.0 (u = UZAT
          bandinda olup s3,s4'u kosulmamis H09/H10 sayisi); H08b UZAT: C + 1.2 <= 8.0 (istisna <= 8.8); B384 s3,s4:
          C + 0.71 <= 8.0.

Kullanim (WS kokunden):
  python scripts/tur4_ikincil.py                                  # -> sonuclar/tur4-ikincil.csv
  python scripts/tur4_ikincil.py --bolum kapi                     # yalniz ebeveyn kapisi
  python scripts/tur4_ikincil.py --yedek --bolum kart adalet      # yedek mod (ebeveyn H05)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

WS = Path(__file__).resolve().parents[1]


def _modul(ad, yol):
    if ad in sys.modules:
        return sys.modules[ad]
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    sys.modules[ad] = m
    spec.loader.exec_module(m)
    return m


T3 = _modul("tur3_ikincil_yard", WS / "scripts/tur3_ikincil.py")
T2 = T3.T2
SINIF, LA_REF_SABIT, KIRMIZI = T2.SINIF, T2.LA_REF_SABIT, T2.KIRMIZI
oku_json, ort_std, tek_sec, gecmis_oku = T2.oku_json, T2.ort_std, T2.tek_sec, T2.gecmis_oku
olc, Yazici, p_eslestirilmis, lr_uyum, ra_islemleri, egitim_sure = (T3.olc, T3.Yazici, T3.p_eslestirilmis, T3.lr_uyum,
                                                                    T3.ra_islemleri, T3.egitim_sure)

K_AD = "h05-abl-a-onbellek384-img224"
H05_AD, H01_AD, B384, BASE = "h05-cozunurluk-384", "h01-la-kayip", "baseline-onbellek384", "baseline"
K_SABIT = {"0": "20261203-002821_h05-abl-a-onbellek384-img224_s0", "1": "20261203-005157_h05-abl-a-onbellek384-img224_s1",
           "2": "20261203-011449_h05-abl-a-onbellek384-img224_s2"}
H05_SABIT, H01_SABIT = T3.H05_SABIT, T3.H01_SABIT
BASE_SABIT = {"0": "20261201-133702_baseline_s0", "1": "20261201-135513_baseline_s1", "2": "20261201-141326_baseline_s2"}
H01_ORT02, H05_ORT02 = 0.7570, 0.7717       # SIRALAMA Tur 4 kapi (a) sabitleri
K_GERI_AYAR_KART = 0.7065
ONUCUS_AA = 0.6740                          # tur3 A(a) on-ucus ortalamasi (ayni komut)
ONUCUS_H05 = 0.6805                         # tur3 ebeveyn-h05-onucus ortalamasi (0.6974 / 0.6637; yedek mod bilgi)
GEO = T3.GEO
PARAM_K, PARAM_H09 = 4016515, 4089987
SON_EK = {1: "-duman", 2: "-onucus", 3: ""}
KART = {
    "h09-metadata-fuzyon": {"hipotez": "H09", "sure": 1.5, "sure_ust": {1: 1800, 2: 1500, 3: 2700}, "oran3": 1.5, "img": 224,
                            "param": PARAM_H09, "geo": False, "rrc": "0.08,1.0", "h09": True},
    "h10-rrc-olcek-0255": {"hipotez": "H10", "sure": 1.5, "sure_ust": {1: 1800, 2: 1500, 3: 2700}, "oran3": 1.5, "img": 224,
                           "param": PARAM_K, "geo": False, "rrc": "0.255,1.0", "h09": False},
    "h08b-geometrik-ra-224": {"hipotez": "H08b", "sure": 2.0, "sure_ust": {1: 1800, 2: 2000, 3: 3600}, "oran3": 2.0, "img": 224,
                              "param": PARAM_K, "geo": True, "rrc": "0.08,1.0", "h09": False},
    "h09-metadata-fuzyon-384": {"hipotez": "H09", "sure": 1.5, "sure_ust": {1: 1800, 2: 3000, 3: 5400}, "oran3": 1.5, "img": 384,
                                "param": PARAM_H09, "geo": False, "rrc": "0.08,1.0", "h09": True},
}
TAVAN = 0.040
METR = T3.METR
KARARLAR = {}  # varyant -> {"karar":..., "db":..., "n":..., "s34": bool}


def ref_kume_t(K, ad, sabit, son, log_pi, notlar):
    """Toleransli referans kumesi: sabit id'ler + ek seed'ler (s3,s4). Eksikler notlara yazilir, cikis yok."""
    out = {}
    for s, L in K.get(ad, {}).items():
        if s in sabit:
            sec = [d for d in L if d.name == sabit[s]]
            if sec:
                out[s] = sec[0]
            else:
                notlar.append(f"{ad} s{s}: sabit {sabit[s]} damgali bulunamadi")
        else:
            out[s] = tek_sec(L, ad, s, son)
    eksik = [s for s in sabit if s not in out]
    if eksik:
        notlar.append(f"{ad}: sabit seed'ler eksik {eksik} (bu makinede runs/ yok olabilir)")
    return {s: olc(d, log_pi) for s, d in out.items()}


def ort(v):
    return ort_std(v)[0]


def metadata_tek_bacc(kok):
    p = kok / "sonuclar/tur4-metadata-tek.csv"
    if not p.exists():
        return float("nan")
    with open(p, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["metrik"] == "val_bacc":
                return float(r["deger"])
    return float("nan")


# ───────────────────────────── [kapi] ─────────────────────────────
def bolum_kapi(K, h01, h05, kref, Y):
    hip = "kapi"
    s34 = ["3", "4"]
    h01_34 = [h01[s]["val_bacc"] for s in s34 if s in h01]
    h05_34 = [h05[s]["val_bacc"] for s in s34 if s in h05]
    h01_02 = [h01[s]["val_bacc"] for s in ("0", "1", "2") if s in h01]
    if len(h01_34) == 2:
        d_h01 = ort(h01_34) - H01_ORT02
        a_et = "TETIKLENDI -> YEDEK EBEVEYN H05" if d_h01 > 0.010 else "GECTI (K kalir)"
    else:
        d_h01, a_et = float("nan"), f"BEKLENIYOR (H01 s3,s4 tur3b; mevcut {len(h01_34)}/2)"
    d_h05 = ort(h05_34) - H05_ORT02 if len(h05_34) == 2 else float("nan")
    Y.kural("kapi", "h01-la-kayip", hip, "kapi_a_d_H01", d_h01, len(h01_34),
            f"(a) ort(H01 s3,s4) - {H01_ORT02} = {d_h01:+.4f}; esik > +0.010 -> {a_et}; H01 s0-s2 ort (runs) "
            f"{ort(h01_02):.4f} (sabit {H01_ORT02}); s3,s4 = {[round(x, 4) for x in h01_34]}")
    yon = ("ayni yonde > +0.010: kayma kaniti guclenir" if d_h05 > 0.010 else
           ("ters yonde (tahlilde not)" if not math.isnan(d_h01) and not math.isnan(d_h05) and d_h05 * d_h01 < 0 else "-"))
    Y.kural("kapi", "h05-cozunurluk-384", hip, "bilgi_d_H05", d_h05, len(h05_34),
            f"bilgi (karar degil): ort(H05 s3,s4) - {H05_ORT02} = {d_h05:+.4f}; {yon}")
    s5 = [s for s in ("0", "1", "2", "3", "4") if s in kref and s in h05]
    if len(s5) == 5:
        fk = [kref[s]["val_bacc"] - h05[s]["val_bacc"] for s in s5]
        d_b = ort(fk)
        b_et = "TETIKLENDI -> YEDEK EBEVEYN H05" if d_b <= -0.005 else "GECTI (K kalir)"
        p = p_eslestirilmis(fk)
    else:
        fk, d_b, p = [], float("nan"), float("nan")
        b_et = f"BEKLENIYOR (K s3,s4 tur4a ve H05 s3,s4 tur3b; eslesen seed {s5})"
    Y.kural("kapi", K_AD, hip, "kapi_b_K_eksi_H05_n5", d_b, len(s5),
            f"(b) ort_s(K - H05) = {d_b:+.4f} (s {s5}; seed farklari {[round(x, 4) for x in fk]}; p={p:.3f}); esik <= -0.005 -> {b_et}")
    k34 = [kref[s]["val_bacc"] for s in s34 if s in kref]
    k02 = [kref[s]["val_bacc"] for s in ("0", "1", "2") if s in kref]
    Y.kural("kapi", K_AD, hip, "bilgi_K_s34_eksi_s02", ort(k34) - ort(k02) if k34 and k02 else float("nan"), len(k34),
            "oturum-arasi bilgi satiri: ort(K s3,s4; tur-4 VM) - ort(K s0-s2; tur-3 VM)")
    if "TETIKLENDI" in a_et or "TETIKLENDI" in b_et:
        sonuc = "YEDEK MOD (ebeveyn H05): yalniz H09-384 (tur4y / tur4y-b); H10 ve H08b askiya"
    elif "GECTI" in a_et and "GECTI" in b_et:
        sonuc = "EBEVEYN K (a ve b gecti) -> tur4b"
    elif "GECTI" in a_et:
        sonuc = "(a) gecti; (b) BEKLENIYOR -> tur4a'dan sonra yeniden kos"
    else:
        sonuc = "BEKLENIYOR"
    Y.kural("kapi", "-", hip, "ebeveyn_kapisi_sonuc", float("nan"), 0, sonuc)
    Y.ozet.append(("kapi", "ebeveyn", "-", sonuc, f"(a) d_H01={d_h01:+.4f} [{a_et}]; (b) n=5 K-H05={d_b:+.4f} [{b_et}]",
                   f"bilgi d_H05={d_h05:+.4f}"))


# ───────────────────────────── [kart] ─────────────────────────────
def protokol_denetle(v, kart, K, notlar, protokol):
    for asama in (1, 2, 3):
        for s, L in K.get(v + SON_EK[asama], {}).items():
            for d in L:
                mt = (oku_json(d / ".done") or {}).get("metrics") or {}
                rc = oku_json(d / "rakip_config.json") or {}
                ust = kart["sure_ust"].get(asama)
                if ust and mt.get("egitim_sure_sn", 0) > ust:
                    notlar.append(f"{d.name} egitim_sure_sn {mt.get('egitim_sure_sn')} > kart {ust}")
                if mt.get("onbellek_kisa_kenar") != 384 or rc.get("img") != kart["img"]:
                    protokol.append(f"{d.name} onbellek {mt.get('onbellek_kisa_kenar')} / img {rc.get('img')} (384/{kart['img']})")
                if mt.get("param_sayisi") != kart["param"]:
                    protokol.append(f"{d.name} param_sayisi {mt.get('param_sayisi')} != {kart['param']}")
                lr = [r["lr"] for r in gecmis_oku(d)] if (d / "gecmis.csv").exists() else []
                if not lr_uyum(lr, "sabit"):
                    protokol.append(f"{d.name} lr sabit degil")
                eg = rc.get("egitim_donusumu", "")
                bek_scale = "scale=(0.255, 1.0)" if kart["rrc"] == "0.255,1.0" else "scale=(0.08, 1.0)"
                if rc.get("rrc_olcek") != kart["rrc"] or bek_scale not in eg:
                    protokol.append(f"{d.name} rrc_olcek {rc.get('rrc_olcek')} / dizgede {bek_scale} yok (plasebo?)")
                if kart["geo"] and ra_islemleri(rc) != GEO:
                    protokol.append(f"{d.name} RandAugment islemleri {ra_islemleri(rc)} != {GEO}")
                if not kart["geo"] and "RandAugment" in eg:
                    protokol.append(f"{d.name} beklenmeyen RandAugment")
                if kart["h09"]:
                    mc = oku_json(d / "meta_config.json") or {}
                    oz = mc.get("oznitelikler") or []
                    yas = [o for o in oz if any(y in o for y in ("dataset", "dx_type", "diagnosis_confirm", "lesion", "grup_id", "image_id", "label"))]
                    if len(oz) != 18 or yas or mc.get("okunan_sutunlar") != ["age", "sex", "localization"]:
                        protokol.append(f"{d.name} meta_config oznitelik={len(oz)} yasakli={yas} (GECERSIZ, -v2)")
                    if (mc.get("val_yas_eksik_orani") or 1.0) > 0.02:
                        protokol.append(f"{d.name} val yas-eksik orani {mc.get('val_yas_eksik_orani')} > 0.02 (GECERSIZ)")


def onucus_oturum_notu(K, ref_ad, ref_sabit_ort):
    if ref_ad not in K:
        return "on-ucus referansi yok"
    v = [olc_m["val_bacc"] for L in K[ref_ad].values() for olc_m in
         [(oku_json(d / ".done") or {}).get("metrics") or {} for d in L] if "val_bacc" in olc_m]
    if not v:
        return "on-ucus referansi metrik yok"
    fk = ort(v) - ref_sabit_ort
    return (f"ort({ref_ad}) {ort(v):.4f} - tur3 {ref_sabit_ort} = {fk:+.4f}" + (" -> SARI not (> 3.0 puan)" if abs(fk) > 0.030 else ""))


def bolum_kart(a, K, KOS, ref, b384, base, log_pi, Y):
    import numpy as np
    mtek = metadata_tek_bacc(Path(a.kok).resolve())
    oturum = onucus_oturum_notu(K, a.onucus_ref, ONUCUS_AA if not a.yedek else ONUCUS_H05)
    Y.kural("kart", a.onucus_ref, "-", "onucus_oturum_bilgisi", float("nan"), 0, oturum)
    for v in a.varyant:
        kart = KART[v]
        hip = kart["hipotez"]
        notlar, protokol = [], []
        protokol_denetle(v, kart, K, notlar, protokol)
        basarisiz = [f"{d.name} rc={j.get('rc')}" for d, c, j in KOS
                     if c["varyant"] in (v + "-duman", v + "-onucus", v) and j.get("rc") != 0]
        if basarisiz:
            notlar.append(f"basarisiz kosumlar: {basarisiz}")
        oran, oran_top, oran_not = T3.onucus_oran(K, f"{v}-onucus", a.onucus_ref)
        Y.kural("kart", v, hip, "onucus_epoch_sure_orani", oran, 1, oran_not + f" (kart OLDUR esigi > {kart['sure']})")
        if math.isnan(oran):
            on_et = "ON-UCUS YOK"
        elif oran > kart["sure"]:
            on_et = f"ON-UCUS KAPISI: OLDUR (epoch orani {oran:.3f} > {kart['sure']}; butce/uygulama)"
        else:
            on_et = f"ON-UCUS KAPISI: GECTI (epoch orani {oran:.3f} <= {kart['sure']})"
        if protokol:
            on_et += " + PROTOKOL HATASI"
        Y.kural("kart", v, hip, "onucus_kapisi", float("nan"), 1, on_et + (f"; protokol: {protokol}" if protokol else ""))
        if v not in K:
            print(f"[tur4-ikincil] {v}: damgali tam kosum yok — yalniz on-ucus raporu")
            KARARLAR[v] = {"karar": on_et, "db": float("nan"), "n": 0, "s34": False}
            Y.ozet.append(("kart", v, hip, f"TAM VERI YOK; {on_et}", oran_not, f"protokol={protokol or '-'}; notlar={notlar or '-'}"))
            continue
        var_dir = {s: tek_sec(L, v, s, a.son_kosum) for s, L in K[v].items()}
        var = {s: olc(d, log_pi) for s, d in var_dir.items()}
        seeds = sorted(set(var) & set(ref), key=int)
        for s in seeds:
            assert var[s]["ids"] == ref[s]["ids"], f"{v} s{s}: val_pred sirasi referansla ayni degil"
        eslesmeyen = sorted(set(var) ^ set(ref), key=int)
        n = len(seeds)
        if n == 0:
            Y.ozet.append(("kart", v, hip, "REFERANS YOK", "", f"eslesen seed yok (ref {sorted(ref)}; V {sorted(var)})"))
            continue
        for met in METR:
            Y.ekle("kart", v, hip, "varyant", met, {s: var[s][met] for s in seeds}, seeds)
            Y.ekle("kart", v, hip, "referans", met, {s: ref[s][met] for s in seeds}, seeds, a.referans)
        D = {met: Y.ekle("kart", v, hip, "delta", f"d_{met}", {s: var[s][met] - ref[s][met] for s in seeds}, seeds,
                         "geri-ayar: argmax(log p + log pi)" if met == "geri_ayar_bacc" else "")
             for met in METR}
        dla = Y.ekle("kart", v, hip, "delta", "d_LA_ref", {s: var[s]["val_bacc"] - LA_REF_SABIT[s] for s in seeds if s in LA_REF_SABIT},
                     [s for s in seeds if s in LA_REF_SABIT], "bilgi: V - (baseline256 + post-hoc LA tau=1)")
        sb = [s for s in seeds if s in b384]
        drak = Y.ekle("kart", v, hip, "rakip", "d_vs_B384", {s: var[s]["val_bacc"] - b384[s]["val_bacc"] for s in sb}, sb,
                      "BIRINCIL rakip satiri: V - baseline-onbellek384 (ayni onbellek, eslestirilmis)")
        dla384 = Y.ekle("kart", v, hip, "rakip", "d_LA_ref384", {s: var[s]["val_bacc"] - b384[s]["posthoc_la_bacc"] for s in sb}, sb,
                        "bilgi: V - (B384 + post-hoc LA tau=1)")
        sbb = [s for s in seeds if s in base]
        dbase = Y.ekle("kart", v, hip, "rakip", "d_vs_baseline256", {s: var[s]["val_bacc"] - base[s]["val_bacc"] for s in sbb}, sbb,
                       "ikincil: V - baseline (256 onbellek; 'onbellek farki dahil')")
        db, d5, dauc, dmel = D["val_bacc"], D["son5"], D["auc_makro"], D["auc_MEL"]
        k = sum(1 for s in seeds if var[s]["val_bacc"] > ref[s]["val_bacc"])
        k_auc_neg = sum(1 for s in seeds if var[s]["auc_makro"] < ref[s]["auc_makro"])
        k_auc_pos = sum(1 for s in seeds if var[s]["auc_makro"] > ref[s]["auc_makro"])
        k_esik = math.ceil(2 * n / 3)
        vb_ort = ort([var[s]["val_bacc"] for s in seeds])
        vb_max = max(var[s]["val_bacc"] for s in seeds)
        sd_v, sd_r = ort_std([var[s]["val_bacc"] for s in seeds])[1], ort_std([ref[s]["val_bacc"] for s in seeds])[1]
        ep_dag = [int(var[s]["en_iyi_epoch"]) for s in seeds]
        p = p_eslestirilmis([var[s]["val_bacc"] - ref[s]["val_bacc"] for s in seeds])
        es_v, es_r = ort([egitim_sure(var[s]) for s in seeds]), ort([egitim_sure(ref[s]) for s in seeds])
        oran3 = es_v / es_r if es_r and not math.isnan(es_r) else float("nan")
        Y.kural("kart", v, hip, "tam_egitim_sure_orani", oran3, n, f"{es_v:.0f}s / {a.referans} {es_r:.0f}s (kart <= {kart['oran3']}; tek tanim)")
        if oran3 > kart["oran3"]:
            notlar.append(f"tam egitim sure orani {oran3:.2f} > kart {kart['oran3']}")
        if D["ece"] > 0.05:
            notlar.append(f"dECE {D['ece']:+.4f} > +0.05 (M7 odunlesim)")
        if sd_r and not math.isnan(sd_v) and sd_v > 2 * sd_r:
            notlar.append(f"seed std {sd_v:.4f} > 2x ebeveyn {sd_r:.4f}")
        incele, oldur, cokus = [], [], []
        if db > TAVAN:
            incele.append(f"db {db:+.4f} > {TAVAN}")
        if not math.isnan(d5) and d5 > TAVAN:
            incele.append(f"d5 {d5:+.4f} > {TAVAN}")
        if dauc > 0.020:
            incele.append(f"dAUC {dauc:+.4f} > +0.020")
        if vb_ort > KIRMIZI or vb_max > KIRMIZI:
            incele.append(f"mutlak val_bacc ort {vb_ort:.4f} / max {vb_max:.4f} > {KIRMIZI}")
        if kart["h09"] and not math.isnan(mtek) and mtek > 0.60:
            incele.append(f"metadata-tek val BAcc {mtek:.4f} > 0.60 (sutun sizintisi kuskusu)")
        if dauc <= -0.010 and k_auc_neg >= k_esik:
            cokus.append(f"dAUC {dauc:+.4f} <= -0.010 ve k_AUC- {k_auc_neg}/{n}")
        if dmel <= -0.025:
            cokus.append(f"dMEL {dmel:+.4f} <= -0.025")
        if db <= 0.005:
            oldur.append(f"db {db:+.4f} <= +0.005")
        if math.isnan(d5):
            oldur.append("d5 hesaplanamadi (20 epoch yok)")
        elif d5 <= 0:
            oldur.append(f"d5 {d5:+.4f} <= 0")
        if cokus:
            oldur.append("AUC COKUSU: " + "; ".join(cokus))
        if not math.isnan(oran) and oran > kart["sure"]:
            oldur.append(f"on-ucus epoch suresi orani {oran:.3f} > {kart['sure']}")
        tut = db >= 0.010 and not math.isnan(d5) and d5 >= 0.010 and k >= k_esik
        if protokol:
            karar = "PROTOKOL HATASI / GECERSIZ (-v2)"
        elif n < 3:
            karar = "YETERSIZ SEED"
        elif incele:
            karar = "INCELE"
        elif oldur:
            karar = "OLDUR"
        elif tut:
            karar = "TUT"
        else:
            karar = f"UZAT ({v} s3,s4 vs {a.referans} s3,s4)" if n < 5 else "OLDUR (n>=5, TUT degil)"
        temsil = dauc > 0 and k_auc_pos >= k_esik and D["geri_ayar_bacc"] >= 0.010
        etiket = ["temsil kazanci" if temsil else "karar-siniri/secim kazanci"]
        if kart["h09"]:
            md = {s: oku_json(var_dir[s] / "metadata_degerlendirme.json") or {} for s in seeds}
            mm = {s: md[s].get("val_bacc_meta_maskeli") for s in seeds if md[s].get("val_bacc_meta_maskeli") is not None}
            ym = {s: md[s].get("val_bacc_yas_maskeli") for s in seeds if md[s].get("val_bacc_yas_maskeli") is not None}
            o_mm = Y.ekle("kart", v, hip, "metadata", "val_bacc_meta_maskeli", mm, seeds, "tum-maskeli val (yalniz rapor)")
            Y.ekle("kart", v, hip, "metadata", "d_meta_maskeli_vs_ref", {s: mm[s] - ref[s]["val_bacc"] for s in mm}, list(mm),
                   f"tum-maskeli - {a.referans} (kart -4.0 ... 0.0)")
            Y.ekle("kart", v, hip, "metadata", "d_yas_maskeli_vs_V", {s: ym[s] - var[s]["val_bacc"] for s in ym}, list(ym),
                   "yas-maskeli - H09 (kart -2.0 ... 0.0)")
            tembel = not math.isnan(o_mm) and o_mm < ort([ref[s]["val_bacc"] for s in seeds]) - 0.030
            etiket.append("MODALITE TEMBELLIGI (K5'te test yas-eksik alt grubu ayri raporu zorunlu)" if tembel
                          else "modalite tembelligi yok")
            etiket.append(f"metadata-tek val BAcc {mtek:.4f} (kart 0.30-0.50; > 0.60 INCELE)")
            bozuk = [s for s in seeds if md[s].get("hata") or abs(md[s].get("yeniden_fark", 1)) > 0.005]
            if bozuk:
                notlar.append(f"metadata_degerlendirme eksik/tutarsiz: {bozuk}")
        if v == "h10-rrc-olcek-0255":
            m1s = [((var[s]["recall_AKIEC"] - ref[s]["recall_AKIEC"]) + (var[s]["recall_BCC"] - ref[s]["recall_BCC"])) / 2 for s in seeds]
            m1 = ort(m1s)
            uy = m1 > 0 and sum(1 for x in m1s if x > 0) >= k_esik and D["auc_AKIEC"] >= 0
            etiket.append(("M1 ile uyumlu" if uy else "kirpma dagilimi etkisi (mekanizma ayrilmadi)")
                          + f" (ort dRecall AKIEC/BCC {m1:+.4f}, {sum(1 for x in m1s if x > 0)}/{n}; dAUC_AKIEC {D['auc_AKIEC']:+.4f})")
        if v == "h08b-geometrik-ra-224":
            kmel = sum(1 for s in seeds if var[s]["auc_MEL"] < ref[s]["auc_MEL"])
            etiket.append(f"renk-ipucu satiri: dMEL AUC {dmel:+.4f} ({kmel}/{n} seed dusus) | H04 (fotometrik dahil, 256): -0.0081 (3/3 dusus)")
            etiket.append(f"risk (d) ort(dRecall AKIEC, BCC) {(D['recall_AKIEC'] + D['recall_BCC']) / 2:+.4f} (kart -0.04 ... +0.02)")
        ep20 = sum(1 for e in ep_dag if e >= 20)
        tetik = protokol + incele + oldur
        KARARLAR[v] = {"karar": karar, "db": db, "n": n, "s34": all(s in var for s in ("3", "4"))}
        Y.kural("kart", v, hip, "karar_mekanik", float("nan"), n,
                f"{karar}; k={k}/{n} (esik {k_esik}); k_AUC-={k_auc_neg} k_AUC+={k_auc_pos}; p(db)={p:.3f}; tetik: {tetik or '-'}; "
                f"etiket: {etiket}; std V/R={sd_v:.4f}/{sd_r:.4f}; en iyi epoch {ep_dag}"
                + (" (>=2 seed ep20: '20 epoch yetersiz' notu)" if ep20 >= 2 else "")
                + (f"; eslesmeyen seed {eslesmeyen}" if eslesmeyen else "") + (f"; kart-ozel UYARI: {notlar}" if notlar else ""))
        Y.ozet.append(("kart", v, hip, karar,
                       f"db={db:+.4f} d5={d5:+.4f} dAUC={dauc:+.4f} dMEL={dmel:+.4f} d_geri={D['geri_ayar_bacc']:+.4f} "
                       f"dMEL_rec={D['recall_MEL']:+.4f} dMEL_NV={D['MEL_NV']:+.4f} dDF_rec={D['recall_DF']:+.4f} dDF_NV={D['DF_NV']:+.4f} "
                       f"d(en_iyi-son5)={D['en_iyi_eksi_son5']:+.4f} k={k}/{n} p={p:.3f} onucus={oran:.3f} tam_oran={oran3:.2f} | "
                       f"V-B384={drak:+.4f} V-base256={dbase:+.4f} dLA={dla:+.4f} dLA384={dla384:+.4f}",
                       f"tetik={tetik or '-'}; {etiket}; notlar={notlar or '-'}; runs={ {s: d.name for s, d in var_dir.items()} }"))


# ───────────────────────────── [adalet] ─────────────────────────────
def bolum_adalet(a, K, KOS, kref, b384, base, Y):
    hip = "ADALET"
    saglik, notlar = [], []
    basarisiz = [f"{d.name} rc={j.get('rc')}" for d, c, j in KOS if c["varyant"].startswith(B384) and j.get("rc") != 0]
    if basarisiz:
        notlar.append(f"basarisiz kosumlar: {basarisiz}")
    if not b384:
        Y.ozet.append(("adalet", B384, hip, "VERI YOK", "", f"notlar={notlar or '-'}"))
        return
    base_rc = next((m["_rc"] for m in base.values()), {})
    for s, m in b384.items():
        rc = m["_rc"]
        ob = rc.get("onbellek_meta") or {}
        if rc.get("img") != 224 or rc.get("loss") != "ce" or rc.get("aug") != "standart" or rc.get("sampler") != "yok" \
                or ob.get("kisa_kenar") != 384 or ob.get("boyut_wh") != [512, 384]:
            saglik.append(f"s{s} img={rc.get('img')} loss={rc.get('loss')} onbellek={ob.get('kisa_kenar')}/{ob.get('boyut_wh')}")
        if base_rc and (rc.get("egitim_donusumu") != base_rc.get("egitim_donusumu")
                        or rc.get("degerlendirme_donusumu") != base_rc.get("degerlendirme_donusumu")):
            saglik.append(f"s{s} donusum dizgeleri baseline'dan farkli")
        if base_rc and rc.get("split_hash") != base_rc.get("split_hash"):
            saglik.append(f"s{s} split_hash baseline'dan farkli")
        if not lr_uyum(m["_lr"], "sabit"):
            saglik.append(f"s{s} lr sabit degil")
    seeds = sorted(set(b384) & set(base), key=int)
    for s in seeds:
        assert b384[s]["ids"] == base[s]["ids"], f"B384 s{s}: val_pred sirasi farkli"
    n = len(seeds)
    es_b, es_0 = ort([egitim_sure(b384[s]) for s in seeds]), ort([egitim_sure(base[s]) for s in seeds])
    oran = es_b / es_0 if es_0 and not math.isnan(es_0) else float("nan")
    Y.kural("adalet", B384, hip, "tam_sure_orani_vs_baseline", oran, n, f"{es_b:.0f}s / {es_0:.0f}s (saglik 1.0-1.4; beklenen ~1.18; < 1.0 -> 256 sizmis olabilir)")
    if not math.isnan(oran) and not (1.0 <= oran <= 1.4):
        saglik.append(f"tam sure orani {oran:.2f} not in [1.0, 1.4]")
    vb = ort([b384[s]["val_bacc"] for s in b384])
    bant = "YESIL" if 0.62 <= vb <= 0.80 else ("SARI (beklenti-ihlali teshisi)" if 0.80 < vb <= 0.84 else
                                               ("KIRMIZI" if vb > 0.84 else "< 0.62 HATA SORUSTURMASI"))
    if bant != "YESIL":
        saglik.append(f"val_bacc ort {vb:.4f} -> {bant}")
    for met in ("val_bacc", "son5", "auc_makro", "auc_MEL", "geri_ayar_bacc", "posthoc_la_bacc", "recall_MEL", "MEL_NV", "ece"):
        Y.ekle("adalet", B384, hip, "B384", met, {s: b384[s][met] for s in sorted(b384, key=int)}, sorted(b384, key=int))
        Y.ekle("adalet", B384, hip, "baseline256", met, {s: base[s][met] for s in seeds}, seeds, BASE)
    fk = {s: b384[s]["val_bacc"] - base[s]["val_bacc"] for s in seeds}
    d_o = Y.ekle("adalet", B384, hip, "delta", "d_o_rakip", fk, seeds, "B384 - baseline (yalniz onbellek 256->384)")
    k = sum(1 for x in fk.values() if x > 0)
    k_esik = math.ceil(2 * n / 3) if n else 99
    if saglik:
        r = "GECERSIZ (saglik; -v2)"
    elif n < 3:
        r = "YETERSIZ SEED"
    elif d_o >= 0.010 and k >= k_esik:
        r = "R1 'onbellek rakibe de yariyor — protokol bulgusu (A12)'"
    elif d_o <= 0.005:
        r = "R2 'kaynak-ayrintisi kazanci yalniz onseli duzeltilmis modelde' (etkilesim)"
    else:
        r = "R3 belirsiz -> s3,s4 (butce kapisi) / K5'te n=5 ile bir kez yeniden"
    sk = sorted(set(kref) & set(b384), key=int)
    dla384 = Y.ekle("adalet", K_AD, hip, "delta", "d_LA_at_384", {s: kref[s]["val_bacc"] - b384[s]["val_bacc"] for s in sk}, sk,
                    "K - B384 (LA-kayip katkisi 384 onbellekte; 256'da H01 - baseline +6.09)")
    fla = {s: kref[s]["val_bacc"] - b384[s]["posthoc_la_bacc"] for s in sk}
    dlaref = Y.ekle("adalet", K_AD, hip, "delta", "d_LA_ref384", fla, sk, "K - (B384 + post-hoc LA tau=1)")
    k_la = sum(1 for x in fla.values() if x > 0)
    et2 = ("LA-kayip katkisi yalniz 256'da iddia edilir (384: onbellek katkisiyla ikame notu)" if dla384 <= 0.005
           else "LA-kayip katkisi 384'te de pozitif")
    et3 = ("'egitim-zamani katki / post-hoc LA'nin otesi' (384)" if dlaref >= 0.010 and k_la >= math.ceil(2 * len(sk) / 3)
           else "'post-hoc esik kaymasina esdeger' (384)")
    Y.kural("adalet", B384, hip, "etiket_mekanik", d_o, n,
            f"{r}; d_o,rakip {d_o:+.4f} k={k}/{n} (esik {k_esik}; beklenti +0.005...+0.025); val_bacc ort {vb:.4f} [{bant}]; "
            f"d_LA@384 {dla384:+.4f} (n={len(sk)}; beklenti +0.035...+0.070) -> {et2}; d_LA_ref384 {dlaref:+.4f} ({k_la}/{len(sk)}) -> {et3}; "
            f"saglik: {saglik or 'tamam'}; notlar: {notlar or '-'} (KARAR URETMEZ)")
    Y.ozet.append(("adalet", B384, hip, r,
                   f"d_o,rakip={d_o:+.4f} k={k}/{n}; B384 ort {vb:.4f} [{bant}]; sure orani {oran:.2f}; d_LA@384={dla384:+.4f}; "
                   f"d_LA_ref384={dlaref:+.4f} ({k_la}/{len(sk)})",
                   f"{et2}; {et3}; saglik={saglik or 'tamam'}; runs={ {s: m['_dir'].name for s, m in b384.items()} }"))


# ───────────────────────────── [guc] ─────────────────────────────
def bolum_guc(kref, h01, h05, Y):
    seeds = sorted(set(kref) & set(h01), key=int)
    n = len(seeds)
    fk = [kref[s]["val_bacc"] - h01[s]["val_bacc"] for s in seeds]
    d = ort(fk) if fk else float("nan")
    k = sum(1 for x in fk if x > 0)
    p = p_eslestirilmis(fk)
    if n < 5:
        et = f"EKSIK (n={n}<5; K s3,s4 tur4a / H01 s3,s4 tur3b bekleniyor)"
    elif d >= 0.010 and k >= 4:
        et = "n=5'te tutarli"
    elif d >= 0.010:
        et = "TANIMSIZ BANT (d >= +1.0 ama k < 4/5) — tahlilciye"
    elif d > 0.005:
        et = "kucuk etki"
    else:
        et = "n=5'te dogrulanmadi"
    for met in ("val_bacc", "son5", "auc_makro", "auc_MEL", "geri_ayar_bacc"):
        Y.ekle("guc", K_AD, "K", "d_kaynak", f"d_kaynak_{met}", {s: kref[s][met] - h01[s][met] for s in seeds}, seeds, "K - H01")
    s5 = sorted(set(kref) & set(h05), key=int)
    fc = [h05[s]["val_bacc"] - kref[s]["val_bacc"] for s in s5]
    dc = Y.ekle("guc", K_AD, "K", "d_coz", "d_coz_val_bacc", {s: h05[s]["val_bacc"] - kref[s]["val_bacc"] for s in s5}, s5, "H05 - K")
    Y.kural("guc", K_AD, "K", "guc_etiketi_d_kaynak", d, n,
            f"{et}; d_kaynak{n}={d:+.4f} k={k}/{n} p={p:.3f}; d_coz{len(s5)}={dc:+.4f} p={p_eslestirilmis(fc):.3f} (duzeltmesiz; E2 etiketi DEGISMEZ — M9)")
    Y.ozet.append(("guc", "K vs H01", "K", et, f"d_kaynak{n}={d:+.4f} k={k}/{n} p={p:.3f}; d_coz{len(s5)}={dc:+.4f}", f"seeds={seeds}"))


# ───────────────────────────── [butce] ─────────────────────────────
def bolum_butce(a, KOS, Y):
    kuy = {}
    for d, c, j in KOS:
        q = c.get("kuyruk") or ""
        if q.startswith("tur4"):
            kuy.setdefault(q, 0.0)
            kuy[q] += float(j.get("sure_sn") or 0)
    C = sum(kuy.values()) / 3600 + a.ek_saat
    Y.kural("butce", "-", "-", "C_tur4_kumulatif_saat", C, len(kuy),
            f"kuyruklar { {q: round(v / 3600, 3) for q, v in kuy.items()} } + ek {a.ek_saat} (onbellek uretimi vb.); tavan 8.0")
    uzat_bekleyen = [v for v in ("h09-metadata-fuzyon", "h10-rrc-olcek-0255")
                     if v in KARARLAR and KARARLAR[v]["karar"].startswith("UZAT") and not KARARLAR[v]["s34"]]
    u = len(uzat_bekleyen)
    tut_var = any(KARARLAR.get(v, {}).get("karar") == "TUT" for v in KARARLAR)
    g1 = C + 1.65 + 0.8 * u
    Y.kural("butce", "h08b-geometrik-ra-224", "H08b", "kapi_H08b_tam", g1, u,
            f"C + 1.65 + 0.8*u = {g1:.2f} (u={u}: {uzat_bekleyen}) -> {'BASLAR' if g1 <= 8.0 else 'ERTELENIR (tur 5; ebeveyn degisirse kosulmaz)'}")
    g2 = C + 1.2
    et = "tur 4'te" if g2 <= 8.0 else ("durma-kritik istisna (C <= 8.8)" if (not tut_var and g2 <= 8.8) else "tur 5'in ilk isi")
    Y.kural("butce", "h08b-geometrik-ra-224", "H08b", "kapi_H08b_UZAT", g2, 0, f"C + 1.2 = {g2:.2f} -> {et} (baska TUT var={tut_var})")
    g3 = C + 0.71
    Y.kural("butce", B384, "ADALET", "kapi_B384_s34", g3, 0, f"C + 0.71 = {g3:.2f} -> {'tur 4c' if g3 <= 8.0 else 'K5'}")
    Y.ozet.append(("butce", "tur4", "-", f"C={C:.2f} GPU-saat", f"H08b tam {g1:.2f} | H08b UZAT {g2:.2f} | B384 s3,s4 {g3:.2f}",
                   f"u={u}; kararlar={ {v: k['karar'][:24] for v, k in KARARLAR.items()} }"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=".")
    ap.add_argument("--bolum", nargs="+", default=["kapi", "kart", "adalet", "guc", "butce"],
                    choices=["kapi", "kart", "adalet", "guc", "butce"])
    ap.add_argument("--yedek", action="store_true", help="yedek mod: ebeveyn H05, varyant h09-metadata-fuzyon-384")
    ap.add_argument("--varyant", nargs="+", default=None)
    ap.add_argument("--onucus-ref", default=None)
    ap.add_argument("--ek-saat", type=float, default=0.0, help="butce: kuyruk disi GPU-saat (orn. onbellek_384 uretimi 0.15)")
    ap.add_argument("--cikti", default="sonuclar/tur4-ikincil.csv")
    ap.add_argument("--son-kosum", action="store_true", help="ayni seed'de birden fazla kosum varsa en yenisini al")
    ap.add_argument("--oz-denetim", action="store_true",
                    help="kod yolu oz-denetimi: kart bolumunde K'ye karsi K, adalet bolumunde baseline'a karsi baseline (d=0 beklenir)")
    a = ap.parse_args()
    import numpy as np

    if a.oz_denetim:
        KART[K_AD] = dict(KART["h10-rrc-olcek-0255"], hipotez="oz-denetim", rrc="0.08,1.0")
        a.varyant = a.varyant or [K_AD]
        a.onucus_ref = a.onucus_ref or "ebeveyn-h05-onucus"
        a.cikti = "sonuclar/tur4-ikincil-ozdenetim.csv" if a.cikti == "sonuclar/tur4-ikincil.csv" else a.cikti
    a.referans = H05_AD if a.yedek else K_AD
    a.onucus_ref = a.onucus_ref or ("ebeveyn-h05-onucus" if a.yedek else "ebeveyn-k-onucus")
    a.varyant = a.varyant or (["h09-metadata-fuzyon-384"] if a.yedek else
                              ["h09-metadata-fuzyon", "h10-rrc-olcek-0255", "h08b-geometrik-ra-224"])
    kok = Path(a.kok).resolve()
    a.kok = str(kok)
    with open(kok / "data/splits/train.csv", encoding="utf-8", newline="") as f:
        lab = [int(r["label_idx"]) for r in csv.DictReader(f)]
    n_c = np.array([lab.count(k) for k in range(len(SINIF))], float)
    log_pi = np.log(n_c / n_c.sum())
    KOS = T2.tum_kosumlar(kok)
    K = T2.basarili(KOS)
    notlar = []
    kref = ref_kume_t(K, K_AD, K_SABIT, a.son_kosum, log_pi, notlar)
    h05 = ref_kume_t(K, H05_AD, H05_SABIT, a.son_kosum, log_pi, notlar)
    h01 = ref_kume_t(K, H01_AD, H01_SABIT, a.son_kosum, log_pi, notlar)
    b384 = ref_kume_t(K, BASE if a.oz_denetim else B384, BASE_SABIT if a.oz_denetim else {}, a.son_kosum, log_pi, notlar)
    base = ref_kume_t(K, BASE, BASE_SABIT, a.son_kosum, log_pi, notlar)
    ref = h05 if a.yedek else kref
    if kref and all(s in kref for s in K_SABIT):
        ga = ort([kref[s]["geri_ayar_bacc"] for s in K_SABIT])
        if abs(ga - K_GERI_AYAR_KART) > 5e-4:
            print(f"UYARI: K geri-ayar BAcc ort {ga:.4f} != kart {K_GERI_AYAR_KART}")
    print(f"[tur4-ikincil] referans {a.referans}: { {s: m['_dir'].name for s, m in sorted(ref.items())} }; "
          f"K seed {sorted(kref, key=int)} H05 {sorted(h05, key=int)} H01 {sorted(h01, key=int)} B384 {sorted(b384, key=int)} "
          f"baseline {sorted(base, key=int)}" + (f"; NOT: {notlar}" if notlar else ""))
    Y = Yazici()
    if "kapi" in a.bolum:
        bolum_kapi(K, h01, h05, kref, Y)
    if "kart" in a.bolum:
        bolum_kart(a, K, KOS, ref, b384, base, log_pi, Y)
    if "adalet" in a.bolum:
        bolum_adalet(a, K, KOS, kref, b384, base, Y)
    if "guc" in a.bolum:
        bolum_guc(kref, h01, h05, Y)
    if "butce" in a.bolum:
        bolum_butce(a, KOS, Y)
    out = Path(a.cikti)
    out = out if out.is_absolute() else kok / out
    Y.yaz(out)
    print("\n| bolum | varyant | kart | karar/etiket (mekanik) | olcum | ayrinti |\n|---|---|---|---|---|---|")
    for o in Y.ozet:
        print("| " + " | ".join(str(x) for x in o) + " |")
    print(f"\n[tur4-ikincil] yazildi: {out} ({len(Y.satirlar)} satir)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
