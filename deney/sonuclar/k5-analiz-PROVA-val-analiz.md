# K5 karar istatistigi — PROVA-val (KARAR DEGIL)

*2026-12-04T08:45:47 · `scripts/k5_test_analiz.py --mod prova` · 29 kosum, 1504 goruntu · bootstrap B=10000, tohum 20261203, sinif-tabakali · protokol `sonuclar/k5-protokol.md` (+ SAPMA-1)*

## Birincil (Holm, m=2)

| P | V vs R | n | Delta (puan) | seed Delta | t p | %95 GA | Holm alt | p_boot | Delta_val | bayrak | karar |
|---|---|---|---:|---|---:|---|---:|---:|---:|---|---|
| P1 | K vs B384 | 3 | +6.82 | +0.0518;+0.0669;+0.0858 | 0.020 | [+3.29, +10.41] | +2.80 | 0.0004 | +6.82 | - | **GECTI (A-olcutu) [PROVA]** |
| P2 | H09@K vs B384-meta | 2 | +3.02 | +0.0260;+0.0344 | 0.088 | [+0.00, +6.14] | +0.00 | 0.0498 | +3.02 | - | **GECTI (A-olcutu) [PROVA]** |

## Ikincil (duzeltmesiz; rakip protokol + kesif)

| ad | V vs R | n | Delta (puan) | %95 GA | p_boot | etiket |
|---|---|---|---:|---|---:|---|
| RAKIP-K | K vs baseline256 | 3 | +8.37 | [+4.92, +12.01] | 0.0002 | rakip yayimlanmis protokol; onbellek farki dahil |
| RAKIP-H09@K | H09@K vs baseline256 | 2 | +11.00 | [+7.01, +15.08] | 0.0002 | rakip yayimlanmis protokol; cok-modlu, rakip goruntu-tek; onbellek farki dahil |
| I-meta384 | H09-384 vs H05 | 3 | +5.60 | [+2.62, +8.83] | 0.0002 | 384'te metadata etkisi |
| I-cozunurluk-meta | H09-384 vs H09@K | 2 | +2.77 | [+0.33, +5.33] | 0.0248 | metadata modelinde cozunurluk (tek fark --img) |
| I-meta224 | H09@K vs K | 2 | +2.70 | [+0.03, +5.44] | 0.0478 | 224'te metadata etkisi |
| I-meta-rakip | B384-meta vs B384 | 3 | +6.01 | [+3.01, +9.08] | 0.0002 | rakipte metadata etkisi |
| I-onbellek | B384 vs baseline256 | 3 | +1.55 | [-1.62, +4.63] | 0.3210 | onbellek 256->384 (R1 adalet) |
| I-kaynak | K vs H01 | 3 | +2.28 | [-0.29, +4.75] | 0.0806 | kaynak ayrintisi (onbellek) LA ebeveyninde |
| I-LA | H01 vs baseline256 | 3 | +6.09 | [+2.41, +9.96] | 0.0016 | LA-kayip |
| I-kaynak-n5 | K vs H01 | 5 | +1.19 | [-0.92, +3.17] | 0.2634 | n=5 (s3,s4 baska oturum) |
| I-cozunurluk-n5 | H05 vs K | 5 | +0.48 | [-2.60, +3.69] | 0.7797 | n=5 (s3,s4 baska oturum) |
| I-zincir-n5 | H05 vs H01 | 5 | +1.67 | [-0.92, +4.31] | 0.2074 | n=5 (s3,s4 baska oturum) |

## Kol ozeti (s0-s2)

| kol | n | BAcc ort +- std | val ort | resmi val ort |
|---|---|---|---|---|
| baseline256 | 3 | 0.6961 +- 0.0069 | 0.6961 | 0.8179 |
| B384 | 3 | 0.7116 +- 0.0161 | 0.7116 | 0.8062 |
| H01 | 3 | 0.7570 +- 0.0178 | 0.7570 | 0.8306 |
| H05 | 3 | 0.7717 +- 0.0050 | 0.7717 | 0.8474 |
| K | 3 | 0.7798 +- 0.0105 | 0.7798 | 0.8582 |
| H09-384 | 3 | 0.8277 +- 0.0138 | 0.8277 | 0.8680 |
| B384-meta | 3 | 0.7717 +- 0.0138 | 0.7717 | 0.8418 |
| H09@K | 2 | 0.8021 +- 0.0136 | 0.8021 | 0.8624 |

## Bayraklar

- **R1**: PROVA: degerlendirilmedi
- **R2**: yok
- **R3**: yok
- **R4**: yok
- **R6**: yok
- **hijyen**: yok
- **ikinci_acilis**: yok
- resmi val ↔ val kol sirasi Spearman rho = 0.952 (n_kol 8)
