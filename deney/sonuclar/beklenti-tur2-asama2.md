# Beklenti Kapısı — kuyruk `tur2` aşama 2 → **GEÇTİ**
*2026-12-02 16:29* · metrik `val_bacc` (max) · beklenti: `tur2.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| ebeveyn-h01-onucus | 2 | 0.6559 | 0.6466, 0.6651 | 223.3 |
| h05-cozunurluk-384-onucus | 2 | 0.6873 | 0.6976, 0.6769 | 547.9 |
| h06-renk-sog-onucus | 2 | 0.7062 | 0.7076, 0.7048 | 353.9 |
| h04-randaugment-onucus | 2 | 0.6443 | 0.6323, 0.6562 | 262.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | ebeveyn-h01-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h05-cozunurluk-384-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h06-renk-sog-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h04-randaugment-onucus: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | ebeveyn-h01-onucus: ort 0.6559 ∈ [0.3, 0.84] (tur1.beklenti.json asama 2 (ayni komut h01-la-kayip-onucus; tur1 olcumu 0.6501/0.6622, n=2); k3 asama-2 gerekcesi: tam egitim YESIL [0.62,0.80], sizinti tavani 0.84 (notlar/literatur-cipa.md §3.3); 3 epoch alt sinir 0.30 = sans 0.143 + ~0.16) |
| 🟢 OK | aralik | h04-randaugment-onucus: ort 0.6443 ∈ [0.3, 0.84] (H04 karti asama 2: k3 asama-2 gerekcesi; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h05-cozunurluk-384-onucus: ort 0.6873 ∈ [0.3, 0.84] (H05 karti asama 2: k3 asama-2 gerekcesi; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h06-renk-sog-onucus: ort 0.7062 ∈ [0.3, 0.84] (H06 karti asama 2: k3 asama-2 gerekcesi; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | yon_vs | h04-randaugment-onucus vs ebeveyn-h01-onucus: yönlü fark -0.01158, beklenen + (en az -0.06) |
| 🟢 OK | yon_vs | h05-cozunurluk-384-onucus vs ebeveyn-h01-onucus: yönlü fark +0.03142, beklenen + (en az -0.04) |
| 🟢 OK | yon_vs | h06-renk-sog-onucus vs ebeveyn-h01-onucus: yönlü fark +0.05032, beklenen + (en az -0.04) |
| 🟢 OK | tavan | h04-randaugment-onucus vs ebeveyn-h01-onucus: kazanç -0.01158 ≤ tavan 0.08  |
| 🟢 OK | tavan | h05-cozunurluk-384-onucus vs ebeveyn-h01-onucus: kazanç +0.03142 ≤ tavan 0.1  |
| 🟢 OK | tavan | h06-renk-sog-onucus vs ebeveyn-h01-onucus: kazanç +0.05032 ≤ tavan 0.08  |
| 🟢 OK | sure_orani | h05-cozunurluk-384-onucus/ebeveyn-h01-onucus süre oranı 2.45 ≤ 4.0 |
| 🟢 OK | sure_orani | h06-renk-sog-onucus/ebeveyn-h01-onucus süre oranı 1.58 ≤ 4.0 |
| 🟢 OK | sure_orani | h04-randaugment-onucus/ebeveyn-h01-onucus süre oranı 1.18 ≤ 4.0 |
| 🟢 OK | ikincil_aralik | ebeveyn-h01-onucus/s0 val_auc_makro=0.932 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-onucus/s0 val_auc_makro=0.9413 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-onucus/s0 val_auc_makro=0.9364 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-h01-onucus/s1 val_auc_makro=0.9327 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h04-randaugment-onucus/s0 val_auc_makro=0.912 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-onucus/s1 val_auc_makro=0.944 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-onucus/s1 val_auc_makro=0.9381 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h04-randaugment-onucus/s1 val_auc_makro=0.924 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-h01-onucus/s0 egitim_sure_sn=216.5 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-onucus/s0 egitim_sure_sn=534 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-onucus/s0 egitim_sure_sn=350.7 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | ebeveyn-h01-onucus/s1 egitim_sure_sn=213.3 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h04-randaugment-onucus/s0 egitim_sure_sn=253.4 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-onucus/s1 egitim_sure_sn=526.8 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-onucus/s1 egitim_sure_sn=332.9 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h04-randaugment-onucus/s1 egitim_sure_sn=254.7 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | ebeveyn-h01-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | ebeveyn-h01-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h04-randaugment-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h06-renk-sog-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h04-randaugment-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
