# Beklenti Kapısı — kuyruk `tur3-v2` aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-03 04:00* · metrik `val_bacc` (max) · beklenti: `tur3-v2.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h05-abl-a-onbellek384-img224 | 3 | 0.7798 | 0.7683, 0.782, 0.7889 | 1378.5 |
| h07-cosine-lr | 3 | 0.7646 | 0.7696, 0.7669, 0.7573 | 2861.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h05-abl-a-onbellek384-img224: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h07-cosine-lr: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | aralik | h05-abl-a-onbellek384-img224: ort 0.7798 ∈ [0.62, 0.84] (SIRALAMA Tur 3 A(a) tam aralik [0.62, 0.84]: notlar/literatur-cipa.md §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84) |
| 🟢 OK | aralik | h07-cosine-lr: ort 0.7646 ∈ [0.62, 0.84] (H07 karti asama 3: literatur-cipa §3.3) |
| 🟡 UYARI | tavan | h07-cosine-lr veya h05-cozunurluk-384 için veri yok |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s1 val_auc_makro=0.9619 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s0 val_auc_makro=0.9654 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s2 val_auc_makro=0.9606 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s0 val_auc_makro=0.9613 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s1 val_auc_makro=0.9635 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s2 val_auc_makro=0.9624 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s1 egitim_sure_sn=1353 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s0 egitim_sure_sn=1397 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s2 egitim_sure_sn=2805 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s0 egitim_sure_sn=2897 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s1 egitim_sure_sn=2824 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s2 egitim_sure_sn=1345 ∈ [60,5400] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s2 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s2 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s2 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224/s2 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟡 UYARI | sure_orani | h05-cozunurluk-384 süresi yok |
