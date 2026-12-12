# Beklenti Kapısı — kuyruk `tur2` aşama 1 → **GEÇTİ**
*2026-12-02 15:42* · metrik `val_bacc` (max) · beklenti: `tur2.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h05-cozunurluk-384-duman | 1 | 0.3187 | 0.3187 | 115.7 |
| h04-randaugment-duman | 1 | 0.263 | 0.263 | 70.5 |
| h06-renk-sog-duman | 1 | 0.3529 | 0.3529 | 74.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h05-cozunurluk-384-duman: ort 0.3187 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H04/H05/H06 kart taslaklari asama 1)) |
| 🟢 OK | aralik | h04-randaugment-duman: ort 0.263 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H04/H05/H06 kart taslaklari asama 1)) |
| 🟢 OK | aralik | h06-renk-sog-duman: ort 0.3529 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H04/H05/H06 kart taslaklari asama 1)) |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-duman/s0 val_auc_makro=0.7718 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h04-randaugment-duman/s0 val_auc_makro=0.7446 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-duman/s0 val_auc_makro=0.7472 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-duman/s0 egitim_sure_sn=106.2 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h04-randaugment-duman/s0 egitim_sure_sn=60.9 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-duman/s0 egitim_sure_sn=66.5 ∈ [1,1800] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h04-randaugment-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-duman/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
