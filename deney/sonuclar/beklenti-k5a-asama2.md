# Beklenti Kapısı — kuyruk `k5a` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-03 15:45* · metrik `val_bacc` (max) · beklenti: `k5a.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| ebeveyn-b384-onucus | 2 | 0.5692 | 0.5823, 0.5561 | 273.7 |
| baseline-onbellek384-meta-onucus | 2 | 0.6989 | 0.7046, 0.6932 | 313.4 |
| h09-metadata-fuzyon-onucus | 2 | 0.758 | 0.7552, 0.7608 | 317.9 |
| ebeveyn-k-onucus | 2 | 0.674 | 0.6725, 0.6755 | 274.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | ebeveyn-b384-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline-onbellek384-meta-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h09-metadata-fuzyon-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | ebeveyn-k-onucus: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | ebeveyn-k-onucus: ort 0.674 ∈ [0.3, 0.84] (ayni komut tur3 h05-abl-a-onbellek384-img224-onucus 0.6756 / 0.6724; k3 asama-2 gerekcesi alt 0.30 = sans 0.143 + ~0.16; ust KIRMIZI 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | aralik | ebeveyn-b384-onucus: ort 0.5692 ∈ [0.3, 0.84] (k3 baseline-onucus (256) 0.5645 / 0.5512; ayni gerekce: alt 0.30, ust KIRMIZI 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h09-metadata-fuzyon-onucus: ort 0.758 ∈ [0.3, 0.84] (H09 karti asama 2 aynen (alt 0.30, ust KIRMIZI 0.84)) |
| 🟢 OK | aralik | baseline-onbellek384-meta-onucus: ort 0.6989 ∈ [0.3, 0.84] (H09 karti asama 2 (ayni dal) aynen (alt 0.30, ust KIRMIZI 0.84)) |
| 🟢 OK | yon_vs | h09-metadata-fuzyon-onucus vs ebeveyn-k-onucus: yönlü fark +0.08403, beklenen + (en az -0.04) |
| 🟢 OK | yon_vs | baseline-onbellek384-meta-onucus vs ebeveyn-b384-onucus: yönlü fark +0.1298, beklenen + (en az -0.04) |
| 🔴 İHLAL | tavan | h09-metadata-fuzyon-onucus vs ebeveyn-k-onucus: kazanç +0.08403 > tavan 0.08 → LİTERATÜRDE GÖRÜLMEMİŞ KADAR İYİ: sızıntı/protokol/rakip bozulması soruşturması |
| 🔴 İHLAL | tavan | baseline-onbellek384-meta-onucus vs ebeveyn-b384-onucus: kazanç +0.1298 > tavan 0.08 → LİTERATÜRDE GÖRÜLMEMİŞ KADAR İYİ: sızıntı/protokol/rakip bozulması soruşturması |
| 🟢 OK | sure_orani | ebeveyn-b384-onucus/ebeveyn-k-onucus süre oranı 1.00 ≤ 1.5 |
| 🟢 OK | sure_orani | baseline-onbellek384-meta-onucus/ebeveyn-k-onucus süre oranı 1.14 ≤ 1.5 |
| 🟢 OK | sure_orani | h09-metadata-fuzyon-onucus/ebeveyn-k-onucus süre oranı 1.16 ≤ 1.5 |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s0 val_auc_makro=0.9347 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s1 val_auc_makro=0.9644 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s0 val_auc_makro=0.9664 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s0 val_auc_makro=0.9594 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s1 val_auc_makro=0.9273 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s1 val_auc_makro=0.9311 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s0 val_auc_makro=0.9327 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s1 val_auc_makro=0.9575 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s0 egitim_sure_sn=267.8 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s1 egitim_sure_sn=278.4 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s0 egitim_sure_sn=281.2 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s0 egitim_sure_sn=281.5 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s1 egitim_sure_sn=265.6 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s1 egitim_sure_sn=259 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s0 egitim_sure_sn=261.6 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s1 egitim_sure_sn=287 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s1 param_sayisi=4.09e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s0 param_sayisi=4.09e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s0 param_sayisi=4.09e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s1 param_sayisi=4.09e+06 ∈ [4016515,4089987] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | baseline-onbellek384-meta-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | ebeveyn-b384-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | ebeveyn-k-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
