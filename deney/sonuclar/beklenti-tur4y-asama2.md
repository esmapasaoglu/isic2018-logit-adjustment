# Beklenti Kapısı — kuyruk `tur4y` aşama 2 → **GEÇTİ**
*2026-12-03 07:16* · metrik `val_bacc` (max) · beklenti: `tur4y.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| ebeveyn-h05-onucus | 2 | 0.6822 | 0.6658, 0.6985 | 543.6 |
| h09-metadata-fuzyon-384-onucus | 2 | 0.7505 | 0.7509, 0.75 | 637.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | ebeveyn-h05-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h09-metadata-fuzyon-384-onucus: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | aralik | ebeveyn-h05-onucus: ort 0.6822 ∈ [0.3, 0.84] (ayni komut tur3 ebeveyn-h05-onucus / tur2 h05-cozunurluk-384-onucus 0.6976 / 0.6769; k3 asama-2 gerekcesi: 3 epoch alt sinir 0.30 = sans 0.143 + ~0.16; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h09-metadata-fuzyon-384-onucus: ort 0.7505 ∈ [0.3, 0.84] (H09 (yedek mod) karti asama 2: k3 asama-2 gerekcesi: 3 epoch alt sinir 0.30 = sans 0.143 + ~0.16; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | yon_vs | h09-metadata-fuzyon-384-onucus vs ebeveyn-h05-onucus: yönlü fark +0.0683, beklenen + (en az -0.04) |
| 🟢 OK | tavan | h09-metadata-fuzyon-384-onucus vs ebeveyn-h05-onucus: kazanç +0.0683 ≤ tavan 0.08  |
| 🟢 OK | sure_orani | h09-metadata-fuzyon-384-onucus/ebeveyn-h05-onucus süre oranı 1.17 ≤ 1.5 |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 val_auc_makro=0.944 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s1 val_auc_makro=0.9528 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 val_auc_makro=0.9412 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s0 val_auc_makro=0.964 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 egitim_sure_sn=524 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s1 egitim_sure_sn=578.7 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 egitim_sure_sn=529.8 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s0 egitim_sure_sn=573.6 ∈ [1,3000] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s1 param_sayisi=4.09e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s0 param_sayisi=4.09e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
