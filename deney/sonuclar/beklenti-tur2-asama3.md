# Beklenti Kapısı — kuyruk `tur2` aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-02 20:05* · metrik `val_bacc` (max) · beklenti: `tur2.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h05-cozunurluk-384 | 3 | 0.7717 | 0.7694, 0.7774, 0.7682 | 2843.8 |
| h04-randaugment | 3 | 0.7644 | 0.7571, 0.7736, 0.7624 | 1464.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h05-cozunurluk-384: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h04-randaugment: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | aralik | h04-randaugment: ort 0.7644 ∈ [0.62, 0.84] (H04 karti asama 3: notlar/literatur-cipa.md §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84) |
| 🟢 OK | aralik | h05-cozunurluk-384: ort 0.7717 ∈ [0.62, 0.84] (H05 karti asama 3: literatur-cipa §3.3) |
| 🟡 UYARI | tavan | h04-randaugment veya h01-la-kayip için veri yok |
| 🟡 UYARI | tavan | h05-cozunurluk-384 veya h01-la-kayip için veri yok |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s1 val_auc_makro=0.9609 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s0 val_auc_makro=0.9594 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s1 val_auc_makro=0.9649 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s2 val_auc_makro=0.9673 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s0 val_auc_makro=0.9653 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s2 val_auc_makro=0.9632 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s1 egitim_sure_sn=2796 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s0 egitim_sure_sn=1450 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s1 egitim_sure_sn=1464 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s2 egitim_sure_sn=2811 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s0 egitim_sure_sn=2863 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s2 egitim_sure_sn=1454 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s2 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h04-randaugment/s2 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟡 UYARI | sure_orani | h01-la-kayip süresi yok |
