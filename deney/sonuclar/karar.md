# K5 karar — ISIC 2018 Task 3 dengesizlik (konu 3.4) · 2026-12-04

**Karar: ÇIKIŞ A — GEÇTİ (P1 ve P2)** → *iyileştirme makalesi*. Tez **görüntü-tek** (P1 geçti); metadata'lı ana mod P2 ile ayrıca destekli. Kullanıcı tam yetki verdi (önerilen seçenek şef tarafından onaylandı; bkz. `orkestrasyon_durumu.md`).

## Kaynak ve bütünlük
- Tek test açılışı: `sonuclar/k5t-kilit-acilis.json` — 2026-12-04T07:25:30Z, test.csv sha256 `296ef236…e855` (= manifest, R3), protokol sha256 `6ede2857…a3a` (SAPMA-1 dahil), plan sha256 `21f1173c…`.
- 30 kaynak koşum (24 birincil s0–s2 + 6 ikincil s3/s4), 1 512 görüntü; hepsi `rc=0`, `test_` hijyeni temiz (R6 yok), ckpt sha256 listeyle eşit (R2 yok).
- R1 (SAPMA-1, belirlenimci GPU yol): K s0 ve H09-384 s0 |Δ| = 0; baseline256 s0 2 örnek farkı, kaynak marjları 0.0 (< 1e-3) → GEÇTİ (`sonuclar/k5t-R1.txt`).
- Ön deneme (07:20Z) CRLF satır sonu nedeniyle bash ayrıştırma hatasıyla adım 0'dan önce düştü; test.csv'ye erişilmedi → test açılışı sayılmaz (`orkestrasyon_durumu.md`).
- Analiz: `sonuclar/k5-test-analiz.md` (`k5_test_analiz.py --mod test`; bootstrap B=10 000, tohum 20261203, sınıf-tabakalı; Holm m=2).

## Birincil (Holm, m=2)
| P | Kıyas | Δ test (puan) | %95 GA | Holm alt | p_boot | Δ val | Bayrak | Karar |
|---|---|---:|---|---:|---:|---:|---|---|
| P1 | K vs B384 | **+7.53** | [+5.27, +9.89] | +4.97 | 0.0002 | +6.82 | — | **GEÇTİ** |
| P2 | H09@K vs B384-meta | **+6.31** | [+3.95, +8.77] | +3.95 | 0.0002 | +3.11 | — | **GEÇTİ** |

Ölçüt (§3/§6, gevşetilmedi): Holm GA alt > 0 ∧ Δ ≥ +1.0 ∧ kırmızı bayrak yok — her ikisi sağlandı.
Seed-eşleştirilmiş farklar: P1 +6.76 / +7.45 / +8.39; P2 +4.60 / +8.84 / +5.51.

## Kırmızı bayraklar
- R1 GEÇTİ (SAPMA-1) · R2 yok · R3 yok · R6 yok · ikinci açılış yok.
- **R4** (tek model > 0.885): en yüksek tek-model test BAcc **0.7930** → yok. k5a aşama-2 tavan ihlalinin (`beklenti-ihlali-k5a.md`) sızıntı kuşkusu test tarafında desteklenmedi.
- **R5** (Δ_test > Δ_val + 4.0): P1 7.53 ≤ 10.82; P2 6.31 ≤ 7.11 → yok (P2'de test kazancı val'in üzerinde; marj 0.80 puan — makalede not).

## Kol özeti (test, s0–s2)
| Kol | Test BAcc ort ± std | Val ort | AUC makro | MEL recall | DF recall |
|---|---|---|---:|---:|---:|
| baseline256 (rakip) | 0.6694 ± 0.0159 | 0.6961 | 0.954 | 0.571 | 0.500 |
| B384 | 0.6487 ± 0.0077 | 0.7116 | 0.954 | 0.581 | 0.508 |
| H01 | 0.7189 ± 0.0090 | 0.7570 | 0.955 | 0.634 | 0.727 |
| H05 | 0.7332 ± 0.0121 | 0.7717 | 0.960 | 0.643 | 0.667 |
| **K** | 0.7240 ± 0.0089 | 0.7798 | 0.953 | 0.614 | 0.712 |
| H09-384 | 0.7747 ± 0.0268 | 0.8277 | 0.966 | 0.731 | 0.788 |
| B384-meta | 0.6973 ± 0.0168 | 0.7717 | 0.962 | 0.561 | 0.644 |
| **H09@K** | 0.7605 ± 0.0096 | 0.8028 | 0.957 | 0.676 | 0.833 |

Rakip test 0.669, literatür bandında (Karabiyik 2026 Tab. 10 tek-model CE+WRS resmî test 0.654 ± 0.009; `notlar/literatur-cipa.md`) → Çıkış C koşulu yok. Resmî val ↔ test kol sırası Spearman ρ = 0.952 (8 kol).

## İkincil (düzeltmesiz, keşif — karar üretmez)
- Rakip protokol: K − baseline256 +5.46 [+3.13, +7.91]; H09@K − baseline256 +9.11 [+6.42, +11.89] (çok-modlu; önbellek farkı dahil).
- LA-kayıp (H01 − baseline256) +4.94 [+2.40, +7.56] — kazancın ana kaynağı.
- Metadata etkisi: 224'te +3.65 [+1.31, +6.03]; 384'te +4.14 [+1.81, +6.53]; rakipte +4.87 [+2.57, +7.13].
- Belirsiz (GA 0'ı kapsar): çözünürlük (H05 − K, n=5) +1.02; kaynak ayrıntısı (K − H01) +0.51; metadata modelinde çözünürlük +1.42.
- Önbellek 256→384 rakipte −2.08 [−4.08, −0.04] (B384 < baseline256) — P1'in referansı B384 olduğundan makalede rakip-protokol satırı (+5.46) birlikte raporlanır.

## Makalede zorunlu notlar
1. SAPMA-1 (belirlenimci test yolu; kullanıcı kararı, test öncesi) — deney kaydı / sınırlılıklar.
2. k5a aşama-2 beklenti tavanı ihlali (mekanik açıklama; eşik gevşetilmedi; k5a-v2 / k5a-r yolu) — deney kaydı.
3. Metadata kullanan kollar için "metadata kullanıldı" notu; leaderboard kıyasları bağlam (ek veri/ensemble yok).
4. Tek-model, 3 seed; SOTA iddiası yok (Codella 2019 ilk 5: 0.845–0.885, ensemble + ek veri).

## Ek (2026-12-04, makale Faz 1.5/5 — yorum değişikliği; ön-kayıtlı karar DEĞİŞMEDİ)
- Sonradan, ön-kayıtsız KEŞİF analizi (`sonuclar/makale-posthoc-la.md`): testte eğitimsiz post-hoc logit ayarı (pLA) P1 kazancının büyük kısmını yeniden üretir; K − (B384+pLA) = +0.54 [−1.32, +2.37]. Bu nedenle makalede K "önerilen yöntem" değil "döngünün seçtiği yapılandırma" olarak anılır; katkı yöntem değil, ölçüm/değerlendirme protokolüdür.
- Metadata kazancının büyük kısmı test anında metadata maskelendiğinde de korunur (k5-test-kol-ozet: H09@K maskeli 0.7504 vs K 0.7240) → kazanç "metadata bilgisi" ile "metadata dalıyla eğitim" arasında ayrıştırılamadı (kontrol kolu yok).
- Çıkış A (P1/P2 GEÇTİ) ve test tek açılış kaydı aynen geçerli.
