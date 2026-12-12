# K5 karar istatistigi — TEST

*2026-12-04T07:56:36 · `scripts/k5_test_analiz.py --mod test` · 30 kosum, 1512 goruntu · bootstrap B=10000, tohum 20261203, sinif-tabakali · protokol `sonuclar/k5-protokol.md` (+ SAPMA-1)*

## Birincil (Holm, m=2)

| P | V vs R | n | Delta (puan) | seed Delta | t p | %95 GA | Holm alt | p_boot | Delta_val | bayrak | karar |
|---|---|---|---:|---|---:|---|---:|---:|---:|---|---|
| P1 | K vs B384 | 3 | +7.53 | +0.0676;+0.0745;+0.0839 | 0.004 | [+5.27, +9.89] | +4.97 | 0.0002 | +6.82 | - | **GECTI (A-olcutu)** |
| P2 | H09@K vs B384-meta | 3 | +6.31 | +0.0460;+0.0884;+0.0551 | 0.039 | [+3.95, +8.77] | +3.95 | 0.0002 | +3.11 | - | **GECTI (A-olcutu)** |

## Ikincil (duzeltmesiz; rakip protokol + kesif)

| ad | V vs R | n | Delta (puan) | %95 GA | p_boot | etiket |
|---|---|---|---:|---|---:|---|
| RAKIP-K | K vs baseline256 | 3 | +5.46 | [+3.13, +7.91] | 0.0002 | rakip yayimlanmis protokol; onbellek farki dahil |
| RAKIP-H09@K | H09@K vs baseline256 | 3 | +9.11 | [+6.42, +11.89] | 0.0002 | rakip yayimlanmis protokol; cok-modlu, rakip goruntu-tek; onbellek farki dahil |
| I-meta384 | H09-384 vs H05 | 3 | +4.14 | [+1.81, +6.53] | 0.0002 | 384'te metadata etkisi |
| I-cozunurluk-meta | H09-384 vs H09@K | 3 | +1.42 | [-0.85, +3.72] | 0.2256 | metadata modelinde cozunurluk (tek fark --img) |
| I-meta224 | H09@K vs K | 3 | +3.65 | [+1.31, +6.03] | 0.0022 | 224'te metadata etkisi |
| I-meta-rakip | B384-meta vs B384 | 3 | +4.87 | [+2.57, +7.13] | 0.0002 | rakipte metadata etkisi |
| I-onbellek | B384 vs baseline256 | 3 | -2.08 | [-4.08, -0.04] | 0.0450 | onbellek 256->384 (R1 adalet) |
| I-kaynak | K vs H01 | 3 | +0.51 | [-1.49, +2.53] | 0.6073 | kaynak ayrintisi (onbellek) LA ebeveyninde |
| I-LA | H01 vs baseline256 | 3 | +4.94 | [+2.40, +7.56] | 0.0002 | LA-kayip |
| I-kaynak-n5 | K vs H01 | 5 | +0.67 | [-0.99, +2.27] | 0.4314 | n=5 (s3,s4 baska oturum) |
| I-cozunurluk-n5 | H05 vs K | 5 | +1.02 | [-1.24, +3.32] | 0.3940 | n=5 (s3,s4 baska oturum) |
| I-zincir-n5 | H05 vs H01 | 5 | +1.69 | [-0.61, +4.07] | 0.1628 | n=5 (s3,s4 baska oturum) |

## Kol ozeti (s0-s2)

| kol | n | BAcc ort +- std | val ort | resmi val ort |
|---|---|---|---|---|
| baseline256 | 3 | 0.6694 +- 0.0159 | 0.6961 | 0.8179 |
| B384 | 3 | 0.6487 +- 0.0077 | 0.7116 | 0.8062 |
| H01 | 3 | 0.7189 +- 0.0090 | 0.7570 | 0.8306 |
| H05 | 3 | 0.7332 +- 0.0121 | 0.7717 | 0.8474 |
| K | 3 | 0.7240 +- 0.0089 | 0.7798 | 0.8582 |
| H09-384 | 3 | 0.7747 +- 0.0268 | 0.8277 | 0.8680 |
| B384-meta | 3 | 0.6973 +- 0.0168 | 0.7717 | 0.8418 |
| H09@K | 3 | 0.7605 +- 0.0096 | 0.8028 | 0.8672 |

## Bayraklar

- **R1**: {'ok': True, 'rapor': ['baseline256/onbellek: GECTI — farkli 2 (<= 2); kaynak marjlari [0.0, 0.0] (< 0.001); fark -9.9e-04', 'baseline256/jpeg: GECTI — farkli 2 (<= 2); kaynak marjlari [0.0, 0.0] (< 0.001); fark -9.9e-04', 'K/onbellek: GECTI — |fark| 0.0e+00 <= 1e-6', 'K/jpeg: GECTI — |fark| 0.0e+00 <= 1e-6', 'H09-384/onbellek: GECTI — |fark| 0.0e+00 <= 1e-6', 'H09-384/jpeg: GECTI — |fark| 0.0e+00 <= 1e-6']}
- **R2**: yok
- **R3**: yok
- **R4**: yok
- **R6**: yok
- **hijyen**: yok
- **ikinci_acilis**: yok
- resmi val ↔ test kol sirasi Spearman rho = 0.952 (n_kol 8)
