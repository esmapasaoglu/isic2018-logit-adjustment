# Beklenti Kapısı — kuyruk `tur4y` aşama 1 → **GEÇTİ**
*2026-12-03 06:36* · metrik `val_bacc` (max) · beklenti: `tur4y.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline-onbellek384-duman | 1 | 0.2939 | 0.2939 | 68.9 |
| h09-metadata-fuzyon-384-duman | 1 | 0.3944 | 0.3944 | 138.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | baseline-onbellek384-duman: ort 0.2939 ∈ [0.0, 1.0] (metrik tanimi geregi BAcc in [0,1] (H09/H10/H08b kart taslaklari asama 1; SIRALAMA adalet kolu duman = saglik)) |
| 🟢 OK | aralik | h09-metadata-fuzyon-384-duman: ort 0.3944 ∈ [0.0, 1.0] (metrik tanimi geregi BAcc in [0,1] (H09/H10/H08b kart taslaklari asama 1; SIRALAMA adalet kolu duman = saglik)) |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-duman/s0 val_auc_makro=0.7393 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-duman/s0 val_auc_makro=0.8404 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-duman/s0 egitim_sure_sn=59.8 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-duman/s0 egitim_sure_sn=115.7 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-duman/s0 param_sayisi=4.09e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
