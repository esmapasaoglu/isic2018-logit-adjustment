# Beklenti Kapısı — kuyruk `tur3` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-02 23:58* · metrik `val_bacc` (max) · beklenti: `tur3.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| ebeveyn-h05-onucus | 2 | 0.6805 | 0.6974, 0.6637 | 545.9 |
| h05-abl-a-onbellek384-img224-onucus | 2 | 0.674 | 0.6756, 0.6724 | 280.8 |
| h07-cosine-lr-onucus | 2 | 0.6887 | 0.6753, 0.7021 | 545.2 |
| h08-geometrik-ra-onucus | 2 | 0.6893 | 0.7086, 0.6701 | 821.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | ebeveyn-h05-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h05-abl-a-onbellek384-img224-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h07-cosine-lr-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h08-geometrik-ra-onucus: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | ebeveyn-h05-onucus: ort 0.6805 ∈ [0.3, 0.84] (ayni komut tur2 h05-cozunurluk-384-onucus: olcum 0.6976 / 0.6769 (n=2); k3 asama-2 gerekcesi: 3 epoch alt sinir 0.30 = sans 0.143 + ~0.16, sizinti tavani 0.84 (notlar/literatur-cipa.md §3.3)) |
| 🟢 OK | aralik | h05-abl-a-onbellek384-img224-onucus: ort 0.674 ∈ [0.3, 0.84] (SIRALAMA Tur 3 A(a) kuyruk beklentisi on-ucus aralik [0.30, 0.84] (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h07-cosine-lr-onucus: ort 0.6887 ∈ [0.3, 0.84] (H07 karti asama 2: k3 asama-2 gerekcesi; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h08-geometrik-ra-onucus: ort 0.6893 ∈ [0.3, 0.84] (H08 karti asama 2: k3 asama-2 gerekcesi; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3)) |
| 🟢 OK | yon_vs | h07-cosine-lr-onucus vs ebeveyn-h05-onucus: yönlü fark +0.008183, beklenen + (en az -0.04) |
| 🟢 OK | yon_vs | h08-geometrik-ra-onucus vs ebeveyn-h05-onucus: yönlü fark +0.008796, beklenen + (en az -0.06) |
| 🟢 OK | tavan | h07-cosine-lr-onucus vs ebeveyn-h05-onucus: kazanç +0.008183 ≤ tavan 0.12  |
| 🟢 OK | tavan | h08-geometrik-ra-onucus vs ebeveyn-h05-onucus: kazanç +0.008796 ≤ tavan 0.08  |
| 🟢 OK | sure_orani | h05-abl-a-onbellek384-img224-onucus/ebeveyn-h05-onucus süre oranı 0.51 ≤ 1.5 |
| 🟢 OK | sure_orani | h07-cosine-lr-onucus/ebeveyn-h05-onucus süre oranı 1.00 ≤ 1.5 |
| 🔴 İHLAL | sure_orani | h08-geometrik-ra-onucus/ebeveyn-h05-onucus süre oranı 1.50 > 1.5 |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 val_auc_makro=0.9413 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s0 val_auc_makro=0.9327 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s1 val_auc_makro=0.9272 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s1 val_auc_makro=0.9332 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s0 val_auc_makro=0.9434 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s0 val_auc_makro=0.9374 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s1 val_auc_makro=0.936 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 val_auc_makro=0.923 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 egitim_sure_sn=530.9 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s0 egitim_sure_sn=270.2 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s1 egitim_sure_sn=259 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s1 egitim_sure_sn=530.6 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s0 egitim_sure_sn=804.9 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s0 egitim_sure_sn=523.4 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s1 egitim_sure_sn=799.1 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 egitim_sure_sn=526.9 ∈ [1,3500] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s0 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 param_sayisi=4.017e+06 ∈ [4016515,4016515] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h05-abl-a-onbellek384-img224-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h07-cosine-lr-onucus/s0 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | h08-geometrik-ra-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |
| 🟢 OK | ikincil_aralik | ebeveyn-h05-onucus/s1 onbellek_kisa_kenar=384 ∈ [384,384] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
