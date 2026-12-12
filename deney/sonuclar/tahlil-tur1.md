# Tur 1 Tahlili — Konu 3.4 ISIC 2018 T3 (K4c, deney-tahlilci mod 2)

*2026-12-02 · ebeveyn: `baseline` (0.6961 ± 0.0069, n=3; runs `20261201-133702/135513/141326_baseline_s*`) · metrik `val_bacc` (max, en iyi val-BAcc epoch'u) · split: iç val (1 504). Test: açılmadı; `test_` anahtarlarına bakılmadı.*

**Girdi:** `hipotezler/H01–H03.md` + `SIRALAMA.md` (ön-kayıtlı kurallar), `sonuclar/leaderboard.md`, `sonuclar/tur1-ikincil.csv` (mekanik kural),
`sonuclar/hata-analizi.md`, `hata-kirilim.csv`, `hata-kirilim-{h01-la-kayip,h02-tersfrekans-ce,h03-dengeli-ornekleme}.csv`,
`sonuclar/beklenti-tur1-asama3.md`, `notlar/literatur-cipa.md` §5, `konu.md`, `gunluk/deney-gunlugu.md`.
**Geçerli koşumlar (9):** `runs/20261202-115232/121201/123126_h01-la-kayip_s{0,1,2}`, `runs/20261202-125053/131022/132958_h02-tersfrekans-ce_s{0,1,2}`,
`runs/20261202-134932/140902/142836_h03-dengeli-ornekleme_s{0,1,2}` (hepsi Tesla T4, `tam_protokol=1`).
Önceki iki tur-1 denemesi (VM kaybı) dosyasızdır → **kanıt değil**; günlükteki ekrandan okunan değerler yalnız tutarlılık yönlendiricisi olarak anıldı.

---

## 0. Özet karar tablosu

| Kart | ort ± std (n=3) | Δb (puan) | p (eşl., düzeltmesiz) | Δ5 (puan) | k | ΔLA (puan), k_LA | Mekanik kural | **Tahlil kararı** |
|---|---|---:|---:|---:|---:|---:|---|---|
| H01 LA-kayıp (τ=1) | 0.7570 ± 0.0178 | **+6.09** | 0.011 | **+6.20** | 3/3 | +0.73, 2/3 | İNCELE (tavan +6.0 aşıldı) | **İNCELE → teşhis kapandı: "eşik üstü, mekanik açıklamalı" (sızıntı/hata yok)**. TUT verilmez (eşik gevşetilmez). |
| H02 ters-frekans CE | 0.7435 ± 0.0178 | +4.74 | 0.017 | +2.92 | 3/3 | −0.62, 1/3 | TUT | **TUT (ödünleşim notlu)** |
| H03 dengeli örnekleme | 0.7308 ± 0.0268 | +3.47 | 0.197 | +2.58 | 3/3 | −1.89, 1/3 | TUT | **TUT (zayıf; ödünleşim + varyans notlu)** |

**İddia etiketi (üçü için ortak):** hiçbir kart ΔLA ≥ +1.0 **ve** k_LA ≥ 2 koşulunu sağlamıyor → makalede yazılabilecek tek ifade:
"eğitim-zamanı dengeleme, eğitim sonrası bedava log-önsel kaydırmasına (post-hoc LA, τ=1) **eşdeğer veya altında**". "Eğitim-zamanı katkı" etiketi **yok**.

Kırmızı bayrak sayısı: **1** (H01 görülmemiş-eşik aşımı → teşhis edildi, temiz). Sarı/ödünleşim notu: 4 (std oranı ×2.6–3.9 üç kartta; H02 AUC/NV-recall bedeli; H03 tek-seed taşıması; H02 sönüm).
Durma kuralı: **tetiklenmedi** (sayaç 0/2). Bütçe: ~8.8 / 60 GPU-saat, tur 1/6.

---

## 1. Ortak S/D/I denetimi (üç kart)

| Kontrol | Bulgu | Durum |
|---|---|---|
| Ön-kayıt (M1) | Kart mtime: H01 2026-12-01 17:47:59, H02 17:48:50, H03 17:50:09 < ilk tam koşum `baslangic` 2026-12-02T11:52:40 (H01 s0) | OK |
| Bütünlük | 9/9 koşumda `argmax(p) == tahmin_idx` oranı 1.000; `val_pred.csv`'den yeniden hesaplanan BAcc = `metrics.json:val_bacc` (6 basamak) | OK |
| Split | 9/9 koşumda `split_sha256` train `0d5c2a6896…`, val `686b131ab8…`, resmi_val `74b384aeef…` = baseline'la aynı | OK |
| Değişikliğin devreye girmesi (plasebo) | H01 `kayip_meta.json` (π = train sayımları, n=8 511); H02 log'da `w={DF 12.41, VASC 10.05, …, NV 0.213}`; H03 log'da epoch-başı sampler histogramı ≈ 1 216/sınıf. Hiçbir varyant ebeveynle bit-bit aynı değil | OK |
| Beklenti kapısı aşama 3 | GEÇTİ (uyarılı): 3 `tavan` + 1 `sure_orani` UYARI'sı "baseline için veri yok" — baseline koşumları kuyruk dışında olduğundan kapı tavanı **denetleyemedi**; tavan bu tahlilde elle denetlendi (aşağıda) | Not: kapı boşluğu |
| Oturumlar arası sürüklenme | Baseline 12-01, varyantlar 12-02 (ayrı VM, ikisi de T4). Aynı koşulun iki oturumdaki ön-uçuşu: baseline-onucus s0 0.5645→0.5664, s1 0.5512→0.5546 (|fark| 0.2–0.3 puan). Kayıp denemelerdeki ekran değerleri (H01 0.7534/0.7405/0.7782) şimdiki koşumlarla 0.1–0.2 puan içinde (yönlendirici) | Sürüklenme ≈ 0.3 puan ≪ etkiler |
| Seed varyansı | Varyant std / baseline std: H01 2.6×, H02 2.6×, H03 3.9× (>2× → raporlanır, kart ikincil (8)) | SARI (rapor) |
| Çoklu karşılaştırma | Bonferroni ×3 bilgi amaçlı: H01 p≈0.032, H02 p≈0.052, H03 p≈0.59. Ön-kayıt gereği karar Δ-eşikleri + yön uyumuyla verildi; "anlamlı" kelimesi yalnız H01/H02 için, düzeltmesiz p ile ve bu not eşliğinde kullanılabilir | Not |
| Süre | Ön-uçuş epoch süresi oranı 0.95 / 0.96 / 0.98 (eşik 2.0); tam koşum ≈ 1 160 s (baseline ≈ 1 080 s) | OK |

---

## 2. H01 — Eğitim-zamanı logit-ayarlı kayıp (τ=1)

**Ölçüm:** 0.7570 ± 0.0178 (s0/s1/s2 = 0.7524 / 0.7420 / 0.7766), Δb **+6.09** (seed: +5.95 / +5.06 / +7.26), p = 0.011, k = 3/3.
Δ5 = **+6.20** (+6.48 / +5.48 / +6.65) — seçim iyimserliği yok (best − son5 = 2.0 puan, baseline 2.1). ΔLA = **+0.73** (+1.27 / −1.05 / +1.96), k_LA = 2/3 → etiket koşulu (≥ +1.0) **sağlanmadı**.
İkincil: makro AUC 0.9609 vs 0.9619 (**−0.10**); MEL AUC 0.906 vs 0.912 (−0.7), BKL 0.942 (≈0); acc −3.66; ECE 0.0846 vs 0.0886 (kötüleşme yok); NLL +0.036;
→NV kaçış 15.76 → **6.40 puan** (−9.4); recall DF 0.471→0.765, VASC 0.905→0.984, MEL 0.556→0.635, NV 0.940→0.861 (−7.9), BCC ≈ (−0.9).
Geri-ayar BAcc (argmax(log p + log π)) 0.654 (baseline ham 0.696'nın 4.2 puan altında); H01 üzerine post-hoc LA (çift ayar) 0.740 (−1.7).

**Kırmızı bayrak:** Δb +6.09 > tavan +6.0 ve Δ5 +6.20 > +6.0 → **İNCELE** (mekanik ve ön-kayıtlı). Mutlak max 0.777 < 0.84 (KIRMIZI tavan değil).

### 2a. İNCELE teşhisi — ön-kayıtlı kontrol listesi (salt okuma; yeni koşum yok)
| # | Kontrol | Sonuç |
|---|---|---|
| (i) | `val_pred.csv` bütünlüğü | argmax = tahmin_idx 1.000 (3/3); yeniden BAcc = metrics.json (0.752359 / 0.741958 / 0.776588) — **temiz** |
| (ii) | log π yalnız eğitim kaybında mı | `varyantlar/h01-la-kayip/kos.py`: `KayipLA.forward = F.cross_entropy(z + τ·log_pi, y)`; değerlendirme `scripts/rakip_kos.py:300–313 tahmin_et` → `softmax(model(x))`, kayıp nesnesini kullanmıyor — **çift ayar yok** |
| (iii) | π train'den mi | `runs/20261202-115232_h01-la-kayip_s0/kayip_meta.json`: n_train 8 511, sayımlar MEL 945 / NV 5 699 / BCC 436 / AKIEC 278 / BKL 934 / DF 98 / VASC 121 = `hata-analizi.md` §2 train sütunu (val değil) — **temiz** |
| (iv) | Split sha256 | baseline ile aynı (bkz. §1) — **temiz** |
| (v) | Geri-ayar BAcc ≈ baseline mı | 0.654 < 0.696: önsel geri eklendiğinde baseline'ın **üstüne çıkmıyor**; makro AUC değişmemiş (−0.1), MEL AUC −0.7 → temsil kazancı yok; kazanç **saf karar sınırı/önsel kaydırması**. Sızıntı yukarı iterdi; yön tersi — **sızıntı işareti yok** |

**Teşhis yargısı:** Aşım **mekanik olarak beklenen eşdeğerliktir**, hata/sızıntı değil:
1. Aynı val'de ölçülmüş post-hoc LA teşhisi zaten **+5.36** (baseline 0.6961 → 0.7497; `hata-analizi.md` §3a); H01 = bu + 0.73 ± 1.58 (ΔLA, n=3; sıfırdan ayırt edilemez).
   Menon 2021 Tab. 3'te LA-kayıp − post-hoc LA farkı +0.3…+2.1 → H01 tam beklenen yerde.
2. Aşım payı 0.09 puan (Δb) / 0.20 puan (Δ5); Δb'nin seed std'si 1.1 puan, oturum sürüklenmesi ≈ 0.3 puan → eşiğe göre istatistiksel olarak ayırt edilemez.
3. Tavan (+6) ECL Tab. 1'in farklı alt-kümedeki +2.0'ından türetildi; kart bu çatışmayı ön-kayıtta yazmış ve İNCELE olasılığını ≈ %20 öngörmüştü.
4. Tüm imzalar saf önsel kaymasıyla tutarlı: AUC sabit, NV recall −7.9, acc −3.7 (post-hoc LA'da −3.7), DF/VASC recall büyük artış, ECE bozulmamış.

**Karar: İNCELE (kapandı — "eşik üstü, mekanik açıklamalı").** Ön-kayıt gereği eşik geriye dönük gevşetilmez → H01'e **TUT etiketi verilmez** ve
"literatür üstü kazanç" diye sunulamaz. Makaledeki doğru cümle: *"LA-kayıp baseline'ı +6.1 puan geçti; bu kazanç aynı modele eğitim sonrası uygulanan
log-önsel kaydırmasıyla (+5.4) istatistiksel olarak ayırt edilemez (ΔLA +0.7 ± 1.6, n=3)."* Teşhis turu için **ek GPU gerekmez**; şef günlüğün arıza
tablosuna "H01 İNCELE: kontrol listesi (i)–(v) temiz; aşım = post-hoc LA eşdeğerliği; eşik değişmedi" satırını yazmalı.
**Öğrenilen:** "Eğitim-zamanı logit ayarı, ISIC 2018 iç val'de post-hoc logit ayarının ötesine geçmedi; BAcc kazancının tamamı karar sınırındaki önsel kaymasıdır (AUC değişmedi)."

---

## 3. H02 — Ters-frekans ağırlıklı CE (k=1)

**Ölçüm:** 0.7435 ± 0.0178 (0.7361 / 0.7305 / 0.7638), Δb **+4.74** (+4.32 / +3.92 / +5.98), p = 0.017, k = 3/3; Δ5 **+2.92** (+2.45 / +2.67 / +3.63); ΔLA **−0.62** (−0.35 / −2.19 / +0.69), k_LA 1/3.
Beklenen aralık (+2.0…+5.0; Gessert 2018 Tab. II +3.8) **içinde**; eşik +8 altı. Mekanik kural: **TUT**.

**Bayrak taraması:** görülmemiş-eşik yok; plasebo yok (ağırlıklar log'da); n=3. **İkincil bedel (ödünleşim, M7 — gizlenmez):**
- Makro AUC 0.9555 vs 0.9619 (**−0.64**, 3/3 seed negatif), MEL AUC 0.892 (−2.0), BKL 0.933 (−0.9), NV 0.942 (−0.8) → ağırlıklandırma Z2 ayrışabilirliğini **kötüleştiriyor** (Gessert 2018 MAUC −0.9 ile tutarlı).
- acc −5.96; NV recall 0.818 (**−12.2**, kart öngörüsü −5…−12'nin ucu); ECE 0.0953 vs 0.0886 (+0.007, < +0.05 eşiği); NLL +0.031.
- **Byrd–Lipton sönümü gözlendi:** Δ(ep 6–10) +6.25 → Δ5 +2.92 (sönüm **3.3 puan**, ≥1 → raporlanır); Δb'nin Δ5'ten 1.8 puan büyük olması seçim iyimserliğinin varyantta arttığını gösterir.
- Geri-ayar BAcc 0.616 (baseline'ın 8.0 puan altında) → temsil kazancı yok.

**Karar: TUT** (kart beklentisi karşılandı, bayrak yok, p<0.05) — **ödünleşim notuyla**: AUC/MEL-AUC bedeli ve eğitim boyunca sönen etki.
**Öğrenilen:** "Ters-frekans ağırlık BAcc'ı +4.7 artırdı ama post-hoc LA'nın altında kaldı (ΔLA −0.6) ve makro AUC'yi −0.6 düşürdü; etkisi eğitim ilerledikçe söndü (Byrd & Lipton 2019 öngörüsü)."

---

## 4. H03 — Sınıf-dengeli örnekleme (WeightedRandomSampler 1/n_c)

**Ölçüm:** 0.7308 ± 0.0268 (0.7159 / 0.7617 / 0.7147), Δb **+3.47** (+2.30 / +7.03 / +1.07), p = 0.197, k = 3/3; Δ5 **+2.58** (+1.94 / +3.67 / +2.14); ΔLA **−1.89** (−2.38 / +0.93 / −4.23), k_LA 1/3.
Beklenen aralık (+1…+4; Gessert 2018 +3.2) içinde; tek seed (s1 +7.03) tavan +7.0'ın hemen üstünde ama kart kuralı ortalamaya bakar (Δb +3.47 < +7). Mekanik kural: **TUT**.

**Bayrak taraması:** görülmemiş-eşik yok (ortalama); NV-çöküş öldürme maddesi tetiklenmedi (NV recall 0.888 > 0.75). **Notlar:**
- **Varyans:** std 3.9× baseline; Δb'nin 2/3'ü tek seed'den (s1). Diğer iki seed +1.1 / +2.3 — TUT eşiği (+1.0) sınırında. p=0.197 → "anlamlı" kelimesi **kullanılamaz**. Δ5 ise üç seed'de tutarlı (+1.9…+3.7, std 0.9) → yön sağlam, büyüklük belirsiz.
- AUC korunuyor (0.9617, −0.02; MEL 0.912 ≈), acc −1.9, NV recall −5.2, ECE ≈ (0.0864), NLL −0.013: **en az ödünleşimli** kart; ama BAcc kazancı da en küçük.
- NLL min epoch 7.7 → 16.3 (aşırı-uyum gecikti; ezber göstergesi beklenenin tersi — azınlık tekrarı erken aşırı uyum üretmedi).
- Sönüm 1.3 puan (ep 6–10 +3.92 → son5 +2.58).

**Karar: TUT (zayıf)** — kural sağlandı; makalede "p=0.20, seed varyansı yüksek" notuyla.
**Öğrenilen:** "Veri-düzeyi dengeleme AUC'yi korurken BAcc'ı +3.5 artırdı; kayıp ağırlığının (+4.7) ve post-hoc LA'nın (ΔLA −1.9) altında kaldı (Gessert 2018 Tab. II −0.6 farkıyla tutarlı yön)."

---

## 5. Tur 1'in bilimsel sonucu (makale tablosu için)

| Müdahale noktası | Δb | Δ5 | ΔLA | ΔAUC | Yorum |
|---|---:|---:|---:|---:|---|
| Logit/marj (H01) | +6.09 | +6.20 | +0.73 | −0.10 | post-hoc LA ≈ |
| Gradyan ağırlığı (H02) | +4.74 | +2.92 | −0.62 | −0.64 | post-hoc LA altı, AUC bedeli, sönüm |
| Veri dağılımı (H03) | +3.47 | +2.58 | −1.89 | −0.02 | post-hoc LA altı, yüksek varyans |
| (referans) post-hoc LA τ=1 baseline'a | +5.36 | — | 0 | 0 | eğitimsiz, bedava |

**Ana mesaj:** Üç A5 müdahalesi de Z1'i (→NV kaçışı 15.8 → 6.4 / 7.6 / 9.3 puan) azalttı; **hiçbiri sıralama kalitesini (AUC) artırmadı** ve hiçbiri
bedava eşik kaymasını +1 puan geçmedi. Yani "dengeli loss" ekseninde bu rejimde ek kazanç kalmadı; kalan hata kütlesi artık Z2 (MEL AUC ≈ 0.91, BKL ≈ 0.94; MEL↔NV/BKL karışıklığı)
ve Z3 (seed/epoch gürültüsü) — her ikisi de **temsil** sorunu. Konu başlığının ikinci yarısı ("güçlü augmentation") tam bu kütleyi hedefleyen ailedir.

---

## 6. Tur 2 önerisi (hipotez-tasarimcisi K4a'ya girdi)

### 6a. Ebeveyn seçimi — **karar kullanıcının/şefin; iki seçenek, öneri işaretli**
SIRALAMA.md kuralı (lafzen): "sonraki ebeveyn = en yüksek Δb'li **TUT**" → **H02**. Ancak H01 İNCELE'si mekanik olarak kapandı ve H01 tüm sıralama ölçütlerinde (Δb, Δ5, ΔLA, AUC) H02'nin üstünde.

| | **Seçenek A (önerilen): ebeveyn = H01 (LA-kayıp)** | Seçenek B (kural-lafzı): ebeveyn = H02 |
|---|---|---|
| Gerekçe | Ham çıktısı zaten dengeli-hata için Fisher-tutarlı ve post-hoc LA'ya eşdeğer → üzerine gelen her Δ **doğrudan "post-hoc LA'nın ötesi"** demektir; bedava eşik kayması karıştırıcısı ortadan kalkar. AUC/ECE bedeli yok. Konu "dengeli loss + güçlü augmentation" bileşimine birebir karşılık gelir. Δ5 +6.2 → seçim gürültüsüne en dayanıklı ebeveyn. | Ön-kayıtlı kuralın harfiyen uygulanması (en temiz denetim izi). |
| Bedel/risk | Ön-kayıtlı ebeveyn kuralından **sapma** → `SIRALAMA.md` tur-2 bölümünde ve günlükte açıkça "H01 İNCELE-mekanik kapandı; ebeveyn kuralı İNCELE-kapalı kartı kapsamıyordu; sapma gerekçesi §2a" diye yazılmalı. Eşik gevşetilmiş sayılmaz: H01'e TUT verilmiyor, yalnız ebeveyn olarak kullanılıyor. | AUC −0.64 / MEL AUC −2.0 ile **Z2'yi kötüleştirmiş** bir ebeveyn; Byrd–Lipton sönümü (augmentation eğitimi uzatırsa daha da sönebilir); DF ağırlığı 12.4 × güçlü artırma etkileşimi tek-değişkenliği bulandırır; ΔLA −0.6 olduğu için tur-2 Δ'ları yine post-hoc LA'ya karşı ayrıca sınanmak zorunda. |

Not: Seçenek B seçilirse bile tur-2 kartları "H02 + X" ile birlikte "H02 + X + post-hoc LA" referansını raporlamalı.

### 6b. Tur 2 hipotezleri post-hoc LA'yı yenmeyi hedeflemeli mi? — **Evet, ama ebeveyn üzerinden örtük olarak**
- Ebeveyn H01 ise ΔLA ölçütü kendiliğinden içerilir (H01 ≈ LA_ref + 0.7): TUT için Δb ≥ +1.0 vs H01 zaten "post-hoc LA'yı ≥ ~+1.7 geçti" demektir. Ayrı bir LA kapısı gerekmez; ancak her karta **önsel-bağımsız ikincil ölçüt** eklenmeli: **makro AUC ve MEL/BKL AUC Δ** (temsil kazancının doğrudan kanıtı) ve geri-ayar BAcc.
- **Ön-uçuşta ΔLA ölçütü önerilmez:** ön-uçuş 3 epoch, n=2; ön-uçuş varyant–baseline farkları (+7.5…+9.6 puan) tam eğitimdekinden büyük ve epoch-arası gürültü (2.0 puan) beklenen tur-2 etkisinden (+1…+3) büyük → karar gücü yok. Ön-uçuş yalnız sağlık kapısı (sonlu, seed farkı, süre oranı, `yon_vs` toleranslı) kalmalı.
- Eşikler çıpadan: artırma/renk **+0…+2, görülmemiş > +4**; çözünürlük **+1…+3, > +5** (`literatur-cipa.md` §5). Ebeveyn değiştiği için H01'e göre Δ ölçülür; tavan ebeveyne göre.

### 6c. Önerilen tur-2 kartları (öncelik sırası; her biri ebeveyne tek değişiklik)
| Sıra | Kart (taslak) | Aile | Tek değişiklik | Hedef hata | Beklenen Δ / eşik | Maliyet | Not |
|---|---|---|---|---|---|---|---|
| 1 | **H04 güçlü artırma (RandAugment)** | A3 | `--aug` → timm `auto_augment="rand-m9-mstd0.5-inc1"` (yeni `ARTIRMALAR` girdisi; RRC/flip/CJ 0.2 aynı) | Z2 (MEL/BKL AUC), Z4 aşırı-uyum (val NLL min ep ~8) | +0…+2 / > +4 | ≈1.2 GPU-saat (CPU artırma süresi ön-uçuşta ölçülmeli; `sure_orani` ≤1.5) | **Konunun çekirdeği.** Risk: 20 epoch'ta eksik-uyum → Δ5 ve NLL min epoch izlenmeli |
| 2 | **H05 çözünürlük 224→384** | A4 | `--img 384` | Z2 (en doğrudan AUC ailesi) | +1…+3 / > +5 | ≈2.7–3 GPU-saat (~×3) | Bellek: b32 T4'te sığmazsa batch değişir → tek-değişken bozulur; ön-uçuşta doğrula |
| 3 | H06 renk sabitliği (Shades of Gray p=6) *veya* güçlü renk artırma | A3/A7 | ön-işleme / CJ şiddeti | Z5 kaynak kayması (rosendahl, histo) | −1…+2 / > +4 (kütüphane-varsayılan) | ≈1.2 | Düşük beklenti; bütçe varsa |
| ops. | H07 cosine lr + EMA | A11 | lr çizelgesi + EMA | Z3 seçim gürültüsü (2 puan) | çıpa yok (0.2–1, kütüphane) | ≈1.1 | Sonraki turların ayrım gücünü artırır; LA-ref karşılaştırması artık ebeveyn içinde olduğundan tur-1'deki engel kalktı |

Tur 2'ye **alınmaması** önerilenler: DRW (H02 sönümü gözlendi ama DRW yine önsel düzeltmesidir → post-hoc LA tavanına takılır; yalnız ablasyon/başarısız-deneme satırı olarak),
focal (çıpa −1…+1), A5 birleşimleri (SIRALAMA "birleştirme yok" kuralı — önseli iki kez düzeltir; H01'e post-hoc LA eklemek zaten −1.7 verdi).
H01 ablasyonu (τ ∈ {0.5, 1.5}) K5'e ertelenebilir.

### 6d. Seed ve güç notu
Tur-2 beklentileri (+1…+3) seed std'sine (varyantlarda 1.8 puan) yakın → n=3'te UZAT bandı olası. Bütçe planında kart başına +0.6 GPU-saat UZAT payı ve
ebeveyn (H01) için seed 3,4 (+0.6, paylaşılan) ayrılmalı. Kazanan/ablasyon için konu.md'deki "mümkünse 5 seed" bu turdan itibaren hedeflenmeli.

---

## 7. Bütçe ve durma kuralı

- **Harcanan:** ~8.8 / 60 GPU-saat (geçerli tur 1 ≈ 3.5; VM kayıplarıyla ziyan ≈ 4.2). **Kalan:** ~51 GPU-saat, 5 tur (tur payı ≈ 10).
  VM kaybı tur başına maliyeti iki katına çıkardı → Drive'a koşum-başı senkron (günlük öneri) bütçenin en ucuz koruması.
- **Durma kuralı** (ardışık 2 turda Δ val_bacc < 0.5 puan → K5): tur 1 Δ = +6.09 (en iyi; TUT'lular arasında +4.74) → **tetiklenmedi, sayaç 0/2**.
  Not: tur 2 artık H01 (veya H02) ebeveynine göre ölçülecek; çıpa beklentisi (+0…+3) eşiğe (0.5) yakın → iki zayıf tur üst üste gelirse K5'e erken geçiş gerçekçi bir senaryo.
- **Tur-2 tahmini:** H04 + H05 ≈ 4–4.5 GPU-saat (+ UZAT payı ≈ 1.8) → tur payı içinde.

---

## 8. Orkestratöre devir notları
1. Kart "Sonuç" bölümleri (ön-kayıtlı bölümler dokunulmadan) bu tahlilin sayıları ve kararlarıyla doldurulmalı (H01: İNCELE-mekanik; H02: TUT-ödünleşim; H03: TUT-zayıf).
2. Günlük tur-1 satırı + arıza tablosuna H01 teşhis satırı.
3. Beklenti kapısındaki `tavan` kuralı baseline koşumları kuyruk dışında olduğu için "veri yok" UYARI'sı verdi → tur-2 `beklenti.json`'da ebeveyn koşumlarının referans olarak görünür olması sağlanmalı (aksi halde görülmemiş-eşik kapısı yalnız tahlilde denetlenir).
4. Ebeveyn kararı (§6a) kullanıcı/şef onayıyla `SIRALAMA.md` tur-2 bölümüne gerekçesiyle yazılmalı.
5. Küçük tutarsızlık (bilgi): `tur1-ikincil.csv` makro AUC (metrics.json, ör. baseline 0.96188) ile `hata-kirilim*.csv` yeniden hesap (0.96207) 4. ondalıkta farklı — 6 ondalıklı olasılık yuvarlaması; karar etkisi yok.
