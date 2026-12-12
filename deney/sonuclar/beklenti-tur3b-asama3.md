# Beklenti Kapısı — kuyruk `tur3b` aşama 3 → **GEÇTİ**
*2026-12-03 06:23* · metrik `val_bacc` (max) · beklenti: `tur3b.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h01-la-kayip | 2 | 0.7759 | 0.7549, 0.7969 | 1217.6 |
| h05-cozunurluk-384 | 2 | 0.7957 | 0.7809, 0.8105 | 2888.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h01-la-kayip: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h05-cozunurluk-384: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | aralik | h05-cozunurluk-384: ort 0.7957 ∈ [0.62, 0.84] (SIRALAMA Tur 3 guc uzatmasi beklentisi aralik [0.62, 0.84] (literatur-cipa §3.3 YESIL alt / KIRMIZI tavan); H05 s0-s2 0.7682/0.7694/0.7774) |
| 🟢 OK | aralik | h01-la-kayip: ort 0.7759 ∈ [0.62, 0.84] (SIRALAMA Tur 3 guc uzatmasi beklentisi aralik [0.62, 0.84] (literatur-cipa §3.3); H01 s0-s2 0.7524/0.7420/0.7766) |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s3 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s3 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h01-la-kayip/s4 tam_protokol=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h05-cozunurluk-384/s4 tam_protokol=1 ∈ [1,1] |
