# Beklenti Kapısı — kuyruk `tur1` aşama 2 → **GEÇTİ**
*2026-12-02 11:52* · metrik `val_bacc` (max) · beklenti: `tur1.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h01-la-kayip-onucus | 2 | 0.6562 | 0.6622, 0.6501 | 218.4 |
| h02-tersfrekans-ce-onucus | 2 | 0.6357 | 0.6497, 0.6218 | 220.6 |
| h03-dengeli-ornekleme-onucus | 2 | 0.6492 | 0.6405, 0.6578 | 224.8 |
| baseline-onucus | 2 | 0.5605 | 0.5664, 0.5546 | 229.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h01-la-kayip-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h02-tersfrekans-ce-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h03-dengeli-ornekleme-onucus: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | baseline-onucus: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | baseline-onucus: ort 0.5605 ∈ [0.3, 0.84] (kuyruk/k3-baseline.beklenti.json asama 2 (ayni kural, ayni kol): Karabiyik 2026 Sensors 26:7198 Tab.4 0.658 ve Gessert 2018 arXiv:1808.01694 Tab.II 0.757 -> tam egitim YESIL [0.62,0.80], sizinti tavani 0.84 (notlar/literatur-cipa.md §3.3); 3 epoch icin alt sinir 0.30 = sans 0.143 + ~0.16; k3 olcumu 0.5579 (n=2)) |
| 🟢 OK | aralik | h01-la-kayip-onucus: ort 0.6562 ∈ [0.3, 0.84] (H01 kart taslagi asama 2: k3-baseline.beklenti.json asama-2 gerekcesi; ust = KIRMIZI tavan 0.84 (literatur-cipa §3.3), gevsetilmedi) |
| 🟢 OK | aralik | h02-tersfrekans-ce-onucus: ort 0.6357 ∈ [0.3, 0.84] (H02 kart taslagi asama 2: k3-baseline asama-2 gerekcesi; ust gevsetilmedi (literatur-cipa §3.3)) |
| 🟢 OK | aralik | h03-dengeli-ornekleme-onucus: ort 0.6492 ∈ [0.3, 0.84] (H03 kart taslagi asama 2: k3-baseline asama-2 gerekcesi; ust gevsetilmedi (literatur-cipa §3.3)) |
| 🟢 OK | yon_vs | h01-la-kayip-onucus vs baseline-onucus: yönlü fark +0.09568, beklenen + (en az -0.03) |
| 🟢 OK | yon_vs | h02-tersfrekans-ce-onucus vs baseline-onucus: yönlü fark +0.07527, beklenen + (en az -0.03) |
| 🟢 OK | yon_vs | h03-dengeli-ornekleme-onucus vs baseline-onucus: yönlü fark +0.08872, beklenen + (en az -0.03) |
| 🟢 OK | tavan | h01-la-kayip-onucus vs baseline-onucus: kazanç +0.09568 ≤ tavan 0.15  |
| 🟢 OK | tavan | h02-tersfrekans-ce-onucus vs baseline-onucus: kazanç +0.07527 ≤ tavan 0.15  |
| 🟢 OK | tavan | h03-dengeli-ornekleme-onucus vs baseline-onucus: kazanç +0.08872 ≤ tavan 0.15  |
| 🟢 OK | sure_orani | h01-la-kayip-onucus/baseline-onucus süre oranı 0.95 ≤ 1.5 |
| 🟢 OK | sure_orani | h02-tersfrekans-ce-onucus/baseline-onucus süre oranı 0.96 ≤ 1.5 |
| 🟢 OK | sure_orani | h03-dengeli-ornekleme-onucus/baseline-onucus süre oranı 0.98 ≤ 1.5 |
| 🟢 OK | ikincil_aralik | h01-la-kayip-onucus/s1 val_auc_makro=0.9327 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce-onucus/s0 val_auc_makro=0.9168 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce-onucus/s1 val_auc_makro=0.9163 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme-onucus/s0 val_auc_makro=0.9318 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h01-la-kayip-onucus/s0 val_auc_makro=0.9321 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s0 val_auc_makro=0.9311 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s1 val_auc_makro=0.9391 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme-onucus/s1 val_auc_makro=0.9304 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | h01-la-kayip-onucus/s1 egitim_sure_sn=211 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce-onucus/s0 egitim_sure_sn=211.1 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce-onucus/s1 egitim_sure_sn=213.8 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme-onucus/s0 egitim_sure_sn=216.6 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h01-la-kayip-onucus/s0 egitim_sure_sn=210.7 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s0 egitim_sure_sn=226.9 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s1 egitim_sure_sn=216.1 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme-onucus/s1 egitim_sure_sn=215.7 ∈ [1,1500] |
