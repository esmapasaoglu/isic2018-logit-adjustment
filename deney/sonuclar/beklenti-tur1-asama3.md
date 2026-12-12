# Beklenti Kapısı — kuyruk `tur1` aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-02 14:48* · metrik `val_bacc` (max) · beklenti: `tur1.beklenti.json` · 9 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h01-la-kayip | 3 | 0.757 | 0.7766, 0.742, 0.7524 | 1164.4 |
| h03-dengeli-ornekleme | 3 | 0.7308 | 0.7617, 0.7147, 0.7159 | 1168.1 |
| h02-tersfrekans-ce | 3 | 0.7435 | 0.7361, 0.7305, 0.7638 | 1170.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h01-la-kayip: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h03-dengeli-ornekleme: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h02-tersfrekans-ce: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 9 başarılı koşum (en az 9) |
| 🟢 OK | aralik | h01-la-kayip: ort 0.757 ∈ [0.62, 0.84] (H01 karti asama 3 (mekanik): notlar/literatur-cipa.md §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84) |
| 🟢 OK | aralik | h02-tersfrekans-ce: ort 0.7435 ∈ [0.62, 0.84] (H02 karti asama 3: literatur-cipa §3.3) |
| 🟢 OK | aralik | h03-dengeli-ornekleme: ort 0.7308 ∈ [0.62, 0.84] (H03 karti asama 3: literatur-cipa §3.3) |
| 🟡 UYARI | tavan | h01-la-kayip veya baseline için veri yok |
| 🟡 UYARI | tavan | h02-tersfrekans-ce veya baseline için veri yok |
| 🟡 UYARI | tavan | h03-dengeli-ornekleme veya baseline için veri yok |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s2 val_auc_makro=0.9625 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s1 val_auc_makro=0.9665 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s1 val_auc_makro=0.9628 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s0 val_auc_makro=0.9538 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s0 val_auc_makro=0.9558 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s2 val_auc_makro=0.9673 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s0 val_auc_makro=0.9551 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s1 val_auc_makro=0.9568 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s2 val_auc_makro=0.9538 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s0 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s1 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s2 egitim_sure_sn=1157 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s1 egitim_sure_sn=1154 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s1 egitim_sure_sn=1163 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s0 egitim_sure_sn=1158 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s0 egitim_sure_sn=1158 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s2 egitim_sure_sn=1158 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme/s0 egitim_sure_sn=1159 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s1 egitim_sure_sn=1167 ∈ [60,3600] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce/s2 egitim_sure_sn=1163 ∈ [60,3600] |
| 🟡 UYARI | sure_orani | baseline süresi yok |
