# Beklenti Kapısı — kuyruk `k3-baseline` aşama 2 → **GEÇTİ**
*2026-12-01 13:37* · metrik `val_bacc` (max) · beklenti: `k3-baseline.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| baseline-onucus | 2 | 0.5579 | 0.5512, 0.5645 | 213.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | baseline-onucus: seed'ler farklı |
| 🟢 OK | aralik | baseline-onucus: ort 0.5579 ∈ [0.3, 0.84] (Cipa: Karabiyik et al. 2026 Sensors 26:7198 Tab.4 (EffNet-B0 duz CE, 20 epoch, Adam 1e-4: 0.658+-0.019) ve Gessert et al. 2018 arXiv:1808.01694 Tab.II (agirliksiz CE 0.757) -> tam egitim YESIL [0.62, 0.80], sizinti tavani 0.84 (notlar/literatur-cipa.md §3.3). Kisaltilmis egitim (3/20 epoch, sabit lr 1e-4) icin ALT sinir gevsetildi: 0.30 = sans (0.143) + ~0.16; 3 epoch'ta azinlik siniflari (DF, VASC) henuz ogrenilmemis olabilir. UST sinir GEVSETILMEDI (0.84 = KIRMIZI sizinti tavani).) |
| 🟢 OK | ikincil_aralik | baseline-onucus/s1 val_bacc=0.5512 ∈ [0.143,0.84] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s0 val_bacc=0.5645 ∈ [0.143,0.84] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s1 val_auc_makro=0.9391 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s0 val_auc_makro=0.9311 ∈ [0.7,0.995] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s1 egitim_sure_sn=199.3 ∈ [1,1500] |
| 🟢 OK | ikincil_aralik | baseline-onucus/s0 egitim_sure_sn=209.7 ∈ [1,1500] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
