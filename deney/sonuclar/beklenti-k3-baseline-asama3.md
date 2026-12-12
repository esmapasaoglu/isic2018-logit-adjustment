# Beklenti Kapısı — kuyruk `k3-baseline` aşama 3 → **GEÇTİ**
*2026-12-01 17:34* · metrik `val_bacc` (max) · beklenti: `k3-baseline.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline | 3 | 0.6961 | 0.6929, 0.6914, 0.704 | 1088.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | baseline: seed'ler farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | baseline: ort 0.6961 ∈ [0.62, 0.8] (notlar/literatur-cipa.md §3.3: lit 0.66 (Karabiyik et al. 2026 Sensors 26:7198 Tab.4, EffNet-B0 duz CE 224, lezyon-gruplu 5-kat OOF, 3 seed) - 0.76 (Gessert et al. 2018 arXiv:1808.01694 Tab.II DenseNet121 agirliksiz CE, lezyon-gruplu CV), tolerans +-0.04 (A1 seed std 0.0188 x2)) |
| 🟢 OK | ikincil_aralik | baseline/s0 val_bacc=0.6929 ∈ [0.143,0.84] |
| 🟢 OK | ikincil_aralik | baseline/s1 val_bacc=0.6914 ∈ [0.143,0.84] |
| 🟢 OK | ikincil_aralik | baseline/s2 val_bacc=0.704 ∈ [0.143,0.84] |
| 🟢 OK | ikincil_aralik | baseline/s0 val_auc_makro=0.9624 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | baseline/s1 val_auc_makro=0.9603 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | baseline/s2 val_auc_makro=0.9636 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | baseline/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline/s0 egitim_sure_sn=1081 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | baseline/s1 egitim_sure_sn=1084 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | baseline/s2 egitim_sure_sn=1079 ∈ [60,3600] |
