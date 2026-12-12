# Hakem tur 2 ekleri (R2-4, R2-11, R2-13) — KEŞİF

**KESIF — sonradan, on-kayitsiz, karar uretmez.** Kayıtlı tahminlerin sonradan analizi; yeni eğitim/çıkarım/test değerlendirmesi yok. *`scripts/makale_hakem_ek2.py` (makale için sonradan eklendi — deney-gelistirici).*

## τ* seçim tanımı (makale_hakem_ek ve bu betik için)

Izgara τ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0}; kural ŷ = argmax[log p − τ·log π], π = train sınıf oranları (aynı log π, log tabanı 5·10⁻⁷). τ* **yalnız iç doğrulamada (1 504)** seçilir; test'te seçim yapılmaz, val'den seçilen τ* aynen uygulanır (test'teki tam τ taraması yalnız betimsel duyarlılık tablosudur). İki seçim türü vardır: **seed başına** — her tohum kendi val BAcc'ını maksimize eden τ'yu kullanır (üç ayrı τ); **ortak** — üç tohumun val BAcc **ortalamasını** maksimize eden **tek** τ, üç tohuma da aynı τ uygulanır. Eşitlikte (koşumdan önce yazıldı) CE rakiplerinde (baseline256, B384) τ = 1'e (CE için Bayes varsayılanı), LA ile eğitilmiş kollarda (K, H01, H05, H09@K) τ = 0'a (ek düzeltme yok) en yakın, sonra küçük τ seçilir. Bu koşumda eşitlik: yok. Kıyaslarda aynı tür eşlenir (ortak↔ortak, seed↔seed). Val'de τ* ile raporlanan BAcc seçimin yapıldığı veride ölçüldüğünden iyimserdir.

## R2-4 Simetrik pLA — τ* (val)

| kol | τ* ortak | τ* seed (s0/s1/s2) |
|---|---:|---|
| K | 0 (ek düzeltme SEÇİLMEDİ) | 0.5 / 0.25 / 0 |
| H01 | 0.5 | 0 / 0.75 / 0 |
| H05 | 0 (ek düzeltme SEÇİLMEDİ) | 0.25 / 0.5 / 0.75 |
| H09@K | 0.25 | 0.5 / 0 / 0.25 |
| baseline256 | 1.5 | 1.5 / 1.25 / 1.5 |
| B384 | 1.25 | 1.25 / 1.5 / 1.25 |

| bölüm | kol | τ=0 | τ=0.25 | τ=0.5 | τ=0.75 | τ=1 | τ=1.25 | τ=1.5 | τ=2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val | K | 77.98 | 77.94 | 77.75 | 77.15 | 76.15 | 74.56 | 73.02 | 68.99 |
| val | H01 | 75.70 | 75.22 | 75.77 | 74.94 | 73.98 | 72.90 | 70.81 | 66.90 |
| val | H05 | 77.17 | 77.00 | 77.01 | 76.90 | 76.79 | 75.78 | 74.39 | 71.20 |
| val | H09@K | 80.28 | 80.38 | 79.58 | 78.54 | 76.38 | 73.09 | 69.42 | 62.04 |
| test | K | 72.40 | 73.52 | 73.22 | 73.71 | 73.49 | 72.01 | 70.06 | 67.33 |
| test | H01 | 71.89 | 72.54 | 72.29 | 72.71 | 72.33 | 71.42 | 70.21 | 67.41 |
| test | H05 | 73.32 | 74.62 | 75.50 | 75.45 | 75.28 | 74.68 | 73.58 | 70.63 |
| test | H09@K | 76.05 | 76.67 | 76.33 | 75.71 | 73.86 | 71.75 | 68.57 | 62.00 |

| bölüm | kol @ τ* | BAcc | ham BAcc | Δ (puan) | not |
|---|---|---:|---:|---:|---|
| val | K+pLA@tau*ortak | 77.98 | 77.98 | +0.00 | tau* (val) = 0; tau*=0: EK DUZELTME SECILMEDI (= ham); VAL: tau* ayni veride secildi, iyimser |
| val | K+pLA@tau*seed | 78.33 | 77.98 | +0.35 | tau* (val) = 0.5;0.25;0; VAL: tau* ayni veride secildi, iyimser |
| val | H01+pLA@tau*ortak | 75.77 | 75.70 | +0.07 | tau* (val) = 0.5; VAL: tau* ayni veride secildi, iyimser |
| val | H01+pLA@tau*seed | 76.24 | 75.70 | +0.54 | tau* (val) = 0;0.75;0; VAL: tau* ayni veride secildi, iyimser |
| val | H05+pLA@tau*ortak | 77.17 | 77.17 | +0.00 | tau* (val) = 0; tau*=0: EK DUZELTME SECILMEDI (= ham); VAL: tau* ayni veride secildi, iyimser |
| val | H05+pLA@tau*seed | 77.85 | 77.17 | +0.68 | tau* (val) = 0.25;0.5;0.75; VAL: tau* ayni veride secildi, iyimser |
| val | H09@K+pLA@tau*ortak | 80.38 | 80.28 | +0.10 | tau* (val) = 0.25; VAL: tau* ayni veride secildi, iyimser |
| val | H09@K+pLA@tau*seed | 80.52 | 80.28 | +0.23 | tau* (val) = 0.5;0;0.25; VAL: tau* ayni veride secildi, iyimser |
| val | baseline256+pLA@tau*ortak | 76.16 | 69.61 | +6.55 | tau* (val) = 1.5; VAL: tau* ayni veride secildi, iyimser |
| val | baseline256+pLA@tau*seed | 76.32 | 69.61 | +6.71 | tau* (val) = 1.5;1.25;1.5; VAL: tau* ayni veride secildi, iyimser |
| val | B384+pLA@tau*ortak | 77.64 | 71.16 | +6.48 | tau* (val) = 1.25; VAL: tau* ayni veride secildi, iyimser |
| val | B384+pLA@tau*seed | 77.85 | 71.16 | +6.69 | tau* (val) = 1.25;1.5;1.25; VAL: tau* ayni veride secildi, iyimser |
| test | K+pLA@tau*ortak | 72.40 | 72.40 | +0.00 | tau* (val) = 0; tau*=0: EK DUZELTME SECILMEDI (= ham) |
| test | K+pLA@tau*seed | 73.40 | 72.40 | +1.00 | tau* (val) = 0.5;0.25;0 |
| test | H01+pLA@tau*ortak | 72.29 | 71.89 | +0.40 | tau* (val) = 0.5 |
| test | H01+pLA@tau*seed | 72.60 | 71.89 | +0.71 | tau* (val) = 0;0.75;0 |
| test | H05+pLA@tau*ortak | 73.32 | 73.32 | +0.00 | tau* (val) = 0; tau*=0: EK DUZELTME SECILMEDI (= ham) |
| test | H05+pLA@tau*seed | 75.13 | 73.32 | +1.81 | tau* (val) = 0.25;0.5;0.75 |
| test | H09@K+pLA@tau*ortak | 76.67 | 76.05 | +0.63 | tau* (val) = 0.25 |
| test | H09@K+pLA@tau*seed | 76.65 | 76.05 | +0.61 | tau* (val) = 0.5;0;0.25 |
| test | baseline256+pLA@tau*ortak | 74.32 | 66.94 | +7.38 | tau* (val) = 1.5 |
| test | baseline256+pLA@tau*seed | 74.26 | 66.94 | +7.32 | tau* (val) = 1.5;1.25;1.5 |
| test | B384+pLA@tau*ortak | 73.02 | 64.87 | +8.15 | tau* (val) = 1.25 |
| test | B384+pLA@tau*seed | 73.02 | 64.87 | +8.16 | tau* (val) = 1.25;1.5;1.25 |

| bölüm | kıyas | V | R | Δ | seed Δ | %95 GA bootstrap | p_boot | %95 GA tohum-t | t p |
|---|---|---:|---:|---:|---|---|---:|---|---:|
| val | (K+pLA tau*ortak)-(baseline256+pLA tau*ortak) | 77.98 | 76.16 | **+1.82** | +2.13 / +1.32 / +2.00 | [-0.16, +3.82] | 0.0704 | [+0.73, +2.90] | 0.019 |
| val | (K+pLA tau*ortak)-(B384+pLA tau*ortak) | 77.98 | 77.64 | **+0.33** | -0.41 / +1.33 / +0.08 | [-1.70, +2.25] | 0.7265 | [-1.90, +2.57] | 0.587 |
| val | (K+pLA tau*seed)-(baseline256+pLA tau*seed) | 78.33 | 76.32 | **+2.01** | +2.16 / +1.85 / +2.00 | [-0.03, +4.04] | 0.0532 | [+1.62, +2.39] | 0.002 |
| val | (K+pLA tau*seed)-(B384+pLA tau*seed) | 78.33 | 77.85 | **+0.47** | -0.38 / +1.73 / +0.08 | [-1.24, +2.18] | 0.5923 | [-2.29, +3.24] | 0.537 |
| test | (K+pLA tau*ortak)-(baseline256+pLA tau*ortak) | 72.40 | 74.32 | **-1.92** | -3.05 / -2.70 / -0.00 | [-3.96, +0.10] | 0.0636 | [-6.06, +2.23] | 0.185 |
| test | (K+pLA tau*ortak)-(B384+pLA tau*ortak) | 72.40 | 73.02 | **-0.62** | -1.85 / +1.05 / -1.06 | [-2.51, +1.26] | 0.5135 | [-4.34, +3.10] | 0.549 |
| test | (K+pLA tau*seed)-(baseline256+pLA tau*seed) | 73.40 | 74.26 | **-0.86** | -2.96 / +0.39 / -0.00 | [-2.84, +1.13] | 0.4018 | [-5.40, +3.69] | 0.503 |
| test | (K+pLA tau*seed)-(B384+pLA tau*seed) | 73.40 | 73.02 | **+0.38** | -1.75 / +3.94 / -1.06 | [-1.34, +2.14] | 0.6851 | [-7.34, +8.09] | 0.852 |

## R2-11 H05 − K makro AUC (aktarma: makale-hakem-ek.csv)

- test: ΔAUC **+0.0067**, bootstrap GA [+0.0014, +0.0122] (p 0.0114), **tohum-t GA [-0.0056, +0.0191]** (t p 0.143); seed Δ 0.012015;0.002167;0.006032
- val: ΔAUC **+0.0012**, bootstrap GA [-0.0056, +0.0073] (p 0.6899), **tohum-t GA [-0.0069, +0.0093]** (t p 0.590); seed Δ -0.000134;-0.001193;0.004928

## R2-13 P1'in pLA ile açıklanan payı

- val: PH-kazanc-B384 +5.92 / P1 +6.82 = **0.868** (nokta oranı, GA'sız)
- test: PH-kazanc-B384 +6.99 / P1 +7.53 = **0.928** (nokta oranı, GA'sız)
