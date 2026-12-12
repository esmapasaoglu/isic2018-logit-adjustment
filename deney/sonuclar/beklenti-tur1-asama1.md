# Beklenti Kapısı — kuyruk `tur1` aşama 1 → **GEÇTİ**
*2026-12-02 11:22* · metrik `val_bacc` (max) · beklenti: `tur1.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h01-la-kayip-duman | 1 | 0.3626 | 0.3626 | 99.3 |
| h02-tersfrekans-ce-duman | 1 | 0.3665 | 0.3665 | 65.9 |
| h03-dengeli-ornekleme-duman | 1 | 0.3858 | 0.3858 | 63.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h01-la-kayip-duman: ort 0.3626 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H01/H02/H03 kart taslaklari asama 1)) |
| 🟢 OK | aralik | h02-tersfrekans-ce-duman: ort 0.3665 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H01/H02/H03 kart taslaklari asama 1)) |
| 🟢 OK | aralik | h03-dengeli-ornekleme-duman: ort 0.3858 ∈ [0.0, 1.0] (metrik tanimi geregi balanced accuracy in [0,1] (H01/H02/H03 kart taslaklari asama 1)) |
| 🟢 OK | ikincil_aralik | h01-la-kayip-duman/s0 val_auc_makro=0.7445 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce-duman/s0 val_auc_makro=0.7001 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme-duman/s0 val_auc_makro=0.7832 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | h01-la-kayip-duman/s0 egitim_sure_sn=72.9 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | h02-tersfrekans-ce-duman/s0 egitim_sure_sn=56.1 ∈ [1,900] |
| 🟢 OK | ikincil_aralik | h03-dengeli-ornekleme-duman/s0 egitim_sure_sn=57 ∈ [1,900] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
