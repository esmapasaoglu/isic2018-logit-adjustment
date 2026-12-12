# Beklenti Kapısı — kuyruk `tur4y` aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-03 16:41* · metrik `val_bacc` (max) · beklenti: `tur4y.beklenti.json` · 7 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h05-abl-a-onbellek384-img224 | 2 | 0.7715 | 0.7774, 0.7655 | 1387.3 |
| baseline-onbellek384 | 3 | 0.7116 | 0.7302, 0.7014, 0.7032 | 1353.9 |
| h09-metadata-fuzyon-384 | 2 | 0.8299 | 0.8431, 0.8166 | 3403.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h05-abl-a-onbellek384-img224: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline-onbellek384: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h09-metadata-fuzyon-384: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟡 UYARI | min_kosum | 7 başarılı koşum (en az 8) |
| 🟢 OK | aralik | h05-abl-a-onbellek384-img224: ort 0.7715 ∈ [0.62, 0.84] (tur3 A(a)=K tam aralik [0.62, 0.84] aynen (SIRALAMA Tur 3 A(a)): notlar/literatur-cipa.md §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84; K s0-s2 0.7820/0.7683/0.7889) |
| 🟢 OK | aralik | baseline-onbellek384: ort 0.7116 ∈ [0.62, 0.8] (SIRALAMA Tur 4 adalet kolu saglik: val_bacc in [0.62, 0.80] (cipa YESIL bandi); 0.80-0.84 SARI -> beklenti-ihlali teshisi (ihlal burada SARI'yi da yakalar), > 0.84 KIRMIZI, < 0.62 hata sorusturmasi) |
| 🟢 OK | aralik | h09-metadata-fuzyon-384: ort 0.8299 ∈ [0.62, 0.84] (H09 karti yedek mod asama 3: notlar/literatur-cipa.md §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84) |
| 🟡 UYARI | tavan | h09-metadata-fuzyon-384 veya h05-cozunurluk-384 için veri yok |
| 🟡 UYARI | sure_orani | h05-cozunurluk-384 süresi yok |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s3 val_auc_makro=0.9619 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s4 val_auc_makro=0.9635 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s0 val_auc_makro=0.9654 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s1 val_auc_makro=0.964 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s2 val_auc_makro=0.9648 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s0 val_auc_makro=0.9739 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s1 val_auc_makro=0.9736 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s3 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s4 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s3 egitim_sure_sn=1383 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s4 egitim_sure_sn=1365 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s0 egitim_sure_sn=1359 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s1 egitim_sure_sn=1356 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s2 egitim_sure_sn=1321 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s0 egitim_sure_sn=3346 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s1 egitim_sure_sn=3343 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s3 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s4 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s0 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s1 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s2 param_sayisi=4.017e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s0 param_sayisi=4.09e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s1 param_sayisi=4.09e+06 ∈ [4016515,4200000] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s3 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s4 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384/s2 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-384/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
