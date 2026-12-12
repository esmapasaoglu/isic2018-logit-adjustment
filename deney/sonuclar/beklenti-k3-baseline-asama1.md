# Beklenti Kapısı — kuyruk `k3-baseline` aşama 1 → **GEÇTİ**
*2026-12-01 13:29* · metrik `val_bacc` (max) · beklenti: `k3-baseline.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline-duman | 1 | 0.2919 | 0.2919 | 80.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | baseline-duman: ort 0.2919 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1]) |
| 🟢 OK | ikincil_aralik | baseline-duman/s0 val_auc_makro=0.7351 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | baseline-duman/s0 egitim_sure_sn=66.9 ∈ [1,900] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
