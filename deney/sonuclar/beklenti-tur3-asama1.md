# Beklenti Kapısı — kuyruk `tur3` aşama 1 → **GEÇTİ**
*2026-12-02 22:44* · metrik `val_bacc` (max) · beklenti: `tur3.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h07-cosine-lr-duman | 1 | 0.2624 | 0.2624 | 111.3 |
| h08-geometrik-ra-duman | 1 | 0.3367 | 0.3367 | 122.5 |
| h05-abl-a-onbellek384-img224-duman | 1 | 0.3156 | 0.3156 | 75.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h07-cosine-lr-duman: ort 0.2624 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H07/H08 kart taslaklari asama 1; SIRALAMA A(a) duman)) |
| 🟢 OK | aralik | h08-geometrik-ra-duman: ort 0.3367 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H07/H08 kart taslaklari asama 1; SIRALAMA A(a) duman)) |
| 🟢 OK | aralik | h05-abl-a-onbellek384-img224-duman: ort 0.3156 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H07/H08 kart taslaklari asama 1; SIRALAMA A(a) duman)) |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-duman/s0 val_auc_makro=0.7468 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-duman/s0 val_auc_makro=0.8011 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-duman/s0 val_auc_makro=0.7482 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-duman/s0 egitim_sure_sn=101.4 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-duman/s0 egitim_sure_sn=115.1 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-duman/s0 egitim_sure_sn=67.4 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-duman/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
