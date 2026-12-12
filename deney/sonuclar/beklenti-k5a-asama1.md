# Beklenti Kapısı — kuyruk `k5a` aşama 1 → **GEÇTİ**
*2026-12-03 15:06* · metrik `val_bacc` (max) · beklenti: `k5a.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline-onbellek384-meta-duman | 1 | 0.2434 | 0.2434 | 72.7 |
| h09-metadata-fuzyon-duman | 1 | 0.2972 | 0.2972 | 72.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | baseline-onbellek384-meta-duman: ort 0.2434 ∈ [0.0, 1.0] (metrik tanimi geregi BAcc in [0,1] (H09 karti asama 1)) |
| 🟢 OK | aralik | h09-metadata-fuzyon-duman: ort 0.2972 ∈ [0.0, 1.0] (metrik tanimi geregi BAcc in [0,1] (H09 karti asama 1)) |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-duman/s0 val_auc_makro=0.8357 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-duman/s0 val_auc_makro=0.6993 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-duman/s0 egitim_sure_sn=58.3 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-duman/s0 egitim_sure_sn=58 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-duman/s0 param_sayisi=4.09e+06 ∈ [4089987,4089987] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-duman/s0 param_sayisi=4.09e+06 ∈ [4089987,4089987] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
