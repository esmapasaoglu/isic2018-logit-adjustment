# Beklenti Kapısı — kuyruk `tur2b` aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-02 21:51* · metrik `val_bacc` (max) · beklenti: `tur2b.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h06-renk-sog | 3 | 0.7526 | 0.7566, 0.7642, 0.737 | 1959.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h06-renk-sog: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | h06-renk-sog: ort 0.7526 ∈ [0.62, 0.84] (H06 karti asama 3: notlar/literatur-cipa.md §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84) |
| 🟡 UYARI | tavan | h06-renk-sog veya h01-la-kayip için veri yok |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s1 val_auc_makro=0.9611 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s0 val_auc_makro=0.9597 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s2 val_auc_makro=0.9602 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s1 egitim_sure_sn=1938 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s0 egitim_sure_sn=1977 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s2 egitim_sure_sn=1934 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h06-renk-sog/s2 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟡 UYARI | sure_orani | h01-la-kayip süresi yok |
