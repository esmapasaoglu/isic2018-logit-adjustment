# Post-hoc logit ayarı (eğitimsiz, τ = 1) — KEŞİF satırı

**KESIF — sonradan, on-kayitsiz, karar uretmez.** Test kilidi 2026-12-04'te bir kez açıldı; bu tablo o açılışta kaydedilmiş `test_pred.csv` olasılıklarının sonradan analizidir (yeni test değerlendirmesi / ikinci açılış değildir). Sonuçlar K5 kararını değiştirmez; Holm düzeltmesi yok.

*`scripts/makale_posthoc_la.py` (makale için sonradan eklendi — deney-gelistirici) · bootstrap `k5_test_analiz.bootstrap` import (B=10000, tohum 20261203, 500'lük parça, sınıf-tabakalı; aynı indeks kümeleri) · seed-eşleştirilmiş s0–s2*

**Kural:** ŷ = argmax_j [log p_j − τ·log π_j], τ = 1; π = train.csv `label_idx` sayımları (MEL 945, NV 5699, BCC 436, AKIEC 278, BKL 934, DF 98, VASC 121; `rakip_kos.py:431` ile aynı; H01 `kayip_meta.json` log π ile max |fark| 0.0e+00).

**Eşdeğerlik:** pred dosyaları yalnız p = softmax(z) içerir. log p_j = z_j − logsumexp(z) ve logsumexp satır sabiti olduğundan argmax(log p − log π) = argmax(z − log π) (softmax kaymaya değişmez). İşaret Menon 2021 post-hoc kuralıdır (**eksi**): eğitimde CE(z + log π) kullanan LA kaybının (H01/K) eğitimsiz karşılığı çıkarımda log π'yi çıkarmaktır (`hata-analizi.md` §3a ile aynı). Sayısal denetimler (test / val): satır toplamı max |Σp − 1| = 3.0e-06 / 3.0e-06; argmax p ≠ kayıtlı tahmin: 0 / 0 örnek (tüm 24 koşum); log tabanı 5e-7 vs 1e-9 farklı karar: 0 / 0; 6-ondalık yuvarlamanın (±5e-7) en kötü durumda değiştirebileceği post-hoc karar: 0 / 0 örnek (9 post-hoc koşum toplamı).

**Metadata kolları (şef ek talebi, aynı madde 2):** B384-meta'ya da aynı train önseliyle (aynı log π) post-hoc LA uygulandı. B384-meta ve H09@K tahmin dosyaları da `rakip_kos.tahmin_et` → softmax **olasılık** tutar (logit değil). Kullanılan dosyalar **tam metadata** modudur: test `test_pred.csv` = `k5_test_degerlendir.py:496` mod `tam` (maskeli modlar ayrı `test_pred_*_maskeli.csv`); denetim: pred'den BAcc = `metrics.test_bacc` (tam) ve ≠ `test_bacc_meta_maskeli`; val `val_pred.csv` = eğitim sonu değerlendirmesi (MetaVeriOnbellek değerlendirme dönüşümünde mod `tam`, `h09 kos.py:176`), pred'den BAcc = `metrics.val_bacc`. Tüm 12 metadata'lı koşumda (6 test + 6 val) GEÇTİ.

## Test (1 512)

| ad | V − R | BAcc V (%) | BAcc R (%) | Δ (puan) | seed Δ | %95 GA | p_boot | t p |
|---|---|---:|---:|---:|---|---|---:|---:|
| PH-LA | H01 − baseline256+postLA | 71.89 | 72.71 | **-0.82** | -0.0302;-0.0190;+0.0245 | [-2.81, +1.20] | 0.4276 | 0.671 |
| PH-K | K − B384+postLA | 72.40 | 71.86 | **+0.54** | -0.0029;+0.0230;-0.0038 | [-1.32, +2.37] | 0.5733 | 0.600 |
| PH-kazanc-b256 | baseline256+postLA − baseline256 | 72.71 | 66.94 | **+5.77** | +0.0541;+0.0750;+0.0438 | [+4.18, +7.44] | 0.0002 | 0.024 |
| PH-kazanc-B384 | B384+postLA − B384 | 71.86 | 64.87 | **+6.99** | +0.0705;+0.0516;+0.0877 | [+5.19, +8.97] | 0.0002 | 0.022 |
| I-LA (baglam) | H01 − baseline256 | 71.89 | 66.94 | **+4.94** | +0.0239;+0.0560;+0.0684 | [+2.40, +7.56] | 0.0002 | 0.065 |
| P1 (dogrulama) | K − B384 | 72.40 | 64.87 | **+7.53** | +0.0676;+0.0745;+0.0839 | [+5.27, +9.89] | 0.0002 | 0.004 |
| PH-H09K | H09@K − B384-meta+postLA | 76.05 | 75.35 | **+0.69** | -0.0086;+0.0281;+0.0014 | [-1.15, +2.52] | 0.4668 | 0.590 |
| PH-kazanc-B384meta | B384-meta+postLA − B384-meta | 75.35 | 69.73 | **+5.62** | +0.0545;+0.0604;+0.0537 | [+3.71, +7.66] | 0.0002 | 0.001 |
| PH-meta-ustu | H09@K − B384+postLA | 76.05 | 71.86 | **+4.19** | +0.0322;+0.0580;+0.0355 | [+1.78, +6.65] | 0.0004 | 0.035 |

## İç val (1 504) — teşhis/bağlam

| ad | V − R | BAcc V (%) | BAcc R (%) | Δ (puan) | seed Δ | %95 GA | p_boot | t p |
|---|---|---:|---:|---:|---|---|---:|---:|
| PH-LA | H01 − baseline256+postLA | 75.70 | 74.97 | **+0.73** | +0.0127;-0.0105;+0.0196 | [-2.52, +4.26] | 0.6857 | 0.507 |
| PH-K | K − B384+postLA | 77.98 | 77.08 | **+0.90** | +0.0062;+0.0134;+0.0073 | [-1.32, +3.12] | 0.4236 | 0.057 |
| PH-kazanc-b256 | baseline256+postLA − baseline256 | 74.97 | 69.61 | **+5.36** | +0.0468;+0.0610;+0.0529 | [+2.90, +8.12] | 0.0002 | 0.006 |
| PH-kazanc-B384 | B384+postLA − B384 | 77.08 | 71.16 | **+5.92** | +0.0456;+0.0535;+0.0784 | [+3.52, +8.55] | 0.0002 | 0.027 |
| I-LA (baglam) | H01 − baseline256 | 75.70 | 69.61 | **+6.09** | +0.0595;+0.0506;+0.0726 | [+2.41, +9.96] | 0.0016 | 0.011 |
| P1 (dogrulama) | K − B384 | 77.98 | 71.16 | **+6.82** | +0.0518;+0.0669;+0.0858 | [+3.29, +10.41] | 0.0004 | 0.020 |
| PH-H09K | H09@K − B384-meta+postLA | 80.28 | 78.21 | **+2.07** | +0.0136;-0.0013;+0.0499 | [+0.05, +4.17] | 0.0430 | 0.306 |
| PH-kazanc-B384meta | B384-meta+postLA − B384-meta | 78.21 | 77.17 | **+1.04** | +0.0125;+0.0357;-0.0170 | [-0.44, +2.56] | 0.1718 | 0.566 |
| PH-meta-ustu | H09@K − B384+postLA | 80.28 | 77.08 | **+3.21** | +0.0360;+0.0377;+0.0226 | [+1.00, +5.55] | 0.0048 | 0.021 |

## Doğrulama

- Bu betikte yeniden hesaplanan P1 (K − B384) ve I-LA (H01 − baseline256), `k5-test-karsilastirma.csv` ile **birebir aynı** (Δ, GA alt/üst, p_boot; max |fark| 3.8e-07) → bootstrap indeks kümeleri karar analiziyle aynı.
- Val'de baseline256 + post-hoc LA, `hata-analizi.md` §3a teşhisiyle (0.7497 ± 0.0090) karşılaştırılmalı (kosum CSV'si).
- Koşum başına satırlar: `sonuclar/makale-posthoc-la-kosum.csv`.
