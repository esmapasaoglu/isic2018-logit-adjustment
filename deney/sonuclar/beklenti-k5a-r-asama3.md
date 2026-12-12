# Beklenti Kapısı — kuyruk `k5a-r` aşama 3 → **GEÇTİ**
*2026-12-04 06:11* · metrik `val_bacc` (max) · beklenti: `k5a-r.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h09-metadata-fuzyon | 1 | 0.8042 | 0.8042 | 1471.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | h09-metadata-fuzyon: ort 0.8042 ∈ [0.62, 0.84] (H09 karti asama 3 aynen: literatur-cipa §3.3 YESIL alt 0.62, KIRMIZI sizinti tavani 0.84 (ortalama; her-seed okumasi k5 ikincilde, tahlil-tur4 §7-2)) |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon/s2 val_auc_makro=0.9644 ∈ [0.9,0.995] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon/s2 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon/s2 egitim_sure_sn=1438 ∈ [60,2700] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon/s2 param_sayisi=4.09e+06 ∈ [4089987,4089987] |
| 🟢 OK | ikincil_aralik | h09-metadata-fuzyon/s2 onbellek_kisa_kenar=384 ∈ [384,384] |
