# Beklenti ihlali teşhisi — k5a aşama 2 (ön-uçuş) · 2026-12-03

**Durum:** `k5a` kademeli kuyruğu aşama-2 kapısında durdu (KUYRUK_RC=3). Aşama 3 koşulmadı. Eşik **gevşetilmedi**.

## İhlaller (Colab log + `sonuclar/beklenti-k5a-asama2.md`, ekrandan okunan değerler — kesin değerler paket indirilince bu dosyaya eklenir)
| Kural | Kol | Referans | Kazanç | Tavan |
|---|---|---|---|---|
| tavan | `h09-metadata-fuzyon-onucus` (s0 0.7552, s1 —) | `ebeveyn-k-onucus` (0.6755 / 0.6725) | +0.0840 | 0.08 |
| tavan | `baseline-onbellek384-meta-onucus` (0.6932 / 0.7046) | `ebeveyn-b384-onucus` (0.5823 / 0.5561) | +0.1298 | 0.08 |

Diğer aşama-2 kuralları (sonlu, seed farkı, süre oranı, aralık) ihlal bildirmedi.

## Hata hipotezleri ve denetim
| Hipotez | Kanıt | Sonuç |
|---|---|---|
| H-a Sızıntı (yasak sütun / val etiketine erişim) | Yeni kollar tur4 H09 koduyla aynı (`k5_birim_kontrol` 34/0/3: H09@K satırları tur4a/b ile 8/8 birebir; B384-meta tek fark metadata dalı, kodlama yalnız age/sex/localization). tur4 H09 kontrol listesi 8/8 temiz (`hipotezler/H09.md` Sonuç; metadata-tek LR 0.332; split lezyon-gruplu, train∩val lezyon 0). | Yeni kanıt yok; reddedilmedi ama desteklenmedi |
| H-b Kurulum / veri yolu hatası | Aynı VM, aynı onbellek_384 (rc=0), duman aşaması geçti, birim kontrol rc=0 | Reddedildi |
| H-c Seed / metrik hesabı | Referans kollar aynı kuyrukta aynı seed'lerle koşuldu; metrik aynı `rakip_kos` köprüsü | Reddedildi |
| H-d Mekanik: metadata 3 epoch'ta erken öğrenmeyi hızlandırıyor (özellikle DF/konum), zayıf ön-uçuş referansı kazancı büyütüyor | B384 ön-uçuşu düz CE ile en zayıf referans (0.57) → en büyük kazanç (+0.13); LA-kayıplı K referansında (0.67) kazanç +0.084; tur4y H09-384'te ön-uçuş kazancı +0.068 (geçti). Tam eğitimde H09 kazancının %75'i DF'den (tahlil-tur4 §3a); konum-maskeli DF recall 1.00 → 0.82 | **Destekleniyor** (mekanik açıklama; H01/H09 İNCELE-kapandı emsali) |

## Karar (şef, tam yetki; ön-kayıtlı yedek yol)
- Tavan ihlali **kayda geçer**, gevşetilmez; ihlal "mekanik açıklamalı" olarak İNCELE'de taşınır.
- Ön-kayıtlı yedek kuyruk **`k5a-v2`** (beklentisi k5a.jsonl'den ÖNCE yazıldı; yalnız aşama 3, kurallar k5a aşama 3 AYNEN: `aralik` [0.62, 0.84] dahil) koşulur. tur4a-v2 emsali.
- Sızıntı kuşkusu test tarafında ön-kayıtlı **R4** (herhangi tek model test BAcc > 0.885 → KIRMIZI) ve k5-protokol §5 ikincil okumasıyla (her-seed 0.84) ayrıca denetlenir.
- Bu kollar K5'te **adil kıyas ablasyonudur** (B384-meta = rakibe aynı metadata; H09@K = ana mod). İhlal, P2'nin (H09@K − B384-meta) her iki tarafını da etkiler; kıyas simetrik kalır.
