# Replikasyon Kapısı — YEŞİL
*2026-12-01 17:34* · metrik `val_bacc` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.66 – 0.76 |
| Kaynak | Karabiyik et al. 2026 Sensors 26:7198 Tab.4 (EffNet-B0 CE 0.658±0.019, lezyon-gruplu 5-kat OOF, 3 seed); Gessert et al. 2018 arXiv:1808.01694 Tab.II (DenseNet121 agirliksiz CE 0.757, lezyon-gruplu 5-kat CV) |
| Tolerans (mutlak) | ±0.04 → kabul aralığı [0.62, 0.8] |
| Bizim baseline (baseline) | **0.6961 ± 0.00689** (n=3 seed: 0, 1, 2) |
| Seed değerleri | 0.6929, 0.6914, 0.704 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
