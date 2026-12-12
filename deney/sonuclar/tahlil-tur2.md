# Tur 2 Tahlili — Konu 3.4 ISIC 2018 T3 (K4c, deney-tahlilci mod 2)

*2026-12-03 · ebeveyn: `h01-la-kayip` (0.7570 ± 0.0178, n=3; runs `20261202-115232/121201/123126_h01-la-kayip_s{0,1,2}`) · metrik `val_bacc` (max, en iyi val-BAcc epoch'u) · split: iç val (1 504). Test: açılmadı; `test_` anahtarlarına bakılmadı.*

**Girdi:** `hipotezler/H04–H06.md` + `SIRALAMA.md` Tur 2 (ön-kayıtlı kurallar), `sonuclar/tur2-ikincil.csv` (`scripts/tur2_ikincil.py`, referans = H01 tam koşumları),
`sonuclar/leaderboard.md`, `hata-kirilim-{h01-la-kayip,h04-randaugment,h05-cozunurluk-384,h06-renk-sog}.csv`, `gunluk/deney-gunlugu.md`, `orkestrasyon_durumu.md`.
Ek salt-okuma denetimi (sayı kaynağı değil, yalnız S/D/I): `runs/*/rakip_config.json` (`onbellek_meta`, `egitim_donusumu`, `baslangic`), H05 `bellek_meta.json`.
**Geçerli koşumlar (9):** `runs/20261202-162933/165355/171829_h04-randaugment_s{0,1,2}`, `runs/20261202-174254/183059/191806_h05-cozunurluk-384_s{0,1,2}`,
`runs/20261202-201330/204642/211914_h06-renk-sog_s{0,1,2}` (Tesla T4, kuyruk `tur2` / `tur2b`).
**p-değerleri (vs H01):** `tur2-ikincil.csv` ve leaderboard'da yok (leaderboard p'si **baseline'a** göredir). Aşağıdaki p'ler tahlilcinin `tur2-ikincil.csv` seed-başı Δ satırlarından
hesapladığı eşleştirilmiş t-testidir (n=3, df=2, düzeltmesiz; `scipy.stats.ttest_1samp`). Tüm Δ'lar **puan** (×100).

---

## 0. Özet karar tablosu

| Kart | ort ± std (n=3) | Δb vs H01 (seed) | p (eşl., vs H01) | Δ5 (seed) | k | ΔAUC makro / ΔMEL / ΔBKL | Δ geri-ayar | ΔLA_ref (k_LA) | Mekanik kural | **Tahlil kararı** |
|---|---|---:|---:|---:|---:|---|---:|---:|---|---|
| H05 384 px | 0.7717 ± 0.0050 | **+1.47** (+1.58 / +2.75 / +0.08) | 0.197 | **+1.23** (+0.47 / +2.17 / +1.05) | 3/3 | +0.35 / +1.98 / +1.86 | +5.27 | +2.20 (3/3) | TUT, etiket "temsil kazancı" | **TUT (ödünleşim + iddia-koşulu notlu)** |
| H04 RandAugment m9 | 0.7644 ± 0.0084 | +0.74 (+0.48 / +3.17 / −1.42) | 0.633 | **−0.28** (−3.83 / +3.42 / −0.42) | 2/3 | +0.15 / −0.81 / +0.04 | +0.64 | +1.47 (3/3) | ÖLDÜR (Δ5 ≤ 0) | **ÖLDÜR** |
| H06 Shades of Gray p=6 | 0.7526 ± 0.0141 | **−0.44** (+1.18 / +1.47 / −3.96) | 0.827 | **−1.47** (−2.62 / +1.19 / −2.98) | 2/3 | −0.06 / −1.37 / +0.10 | +0.62 | +0.29 (2/3) | ÖLDÜR (Δb ≤ +0.5 ve Δ5 ≤ 0) | **ÖLDÜR** |

**Mekanik kararların doğrulaması (csv'den yeniden okundu):**
- H05: Δb 0.0147 ≥ 0.010 ✓, Δ5 0.0123 ≥ 0.010 ✓, k 3/3 ≥ 2 ✓; İNCELE yok (Δb, Δ5 < 0.050; ΔAUC +0.35 < +2.0; max 0.7774 < 0.84); AUC çöküşü yok (ΔAUC > 0; ΔMEL +1.98 > −2.5); ön-uçuş epoch oranı 2.47 ≤ 4.0; OOM yok (`bellek_meta.json` `oom: false`). → **TUT doğrulandı.** İddia etiketi: ΔAUC > 0 ve k_AUC+ = 2/3 (s0 +1.14, s1 −0.57, s2 +0.48) ve Δ geri-ayar +5.27 ≥ +1.0 → "temsil kazancı" **doğrulandı** (ama bkz. §2 zayıflık notu).
- H04: Δb 0.0074 > 0.005 (Δb ayağı tetiklenmedi), **Δ5 −0.0028 ≤ 0 → ÖLDÜR** ✓; AUC çöküşü yok (ΔAUC +0.15; ΔMEL −0.81 > −2.5; k_AUC− = 1); ön-uçuş oranı 1.18 ≤ 2.0. → **ÖLDÜR doğrulandı.**
- H06: **Δb −0.0044 ≤ +0.005 ve Δ5 −0.0147 ≤ 0 → ÖLDÜR** ✓ (iki bağımsız tetik); AUC çöküşü yok (ΔAUC −0.06 > −1.0; ΔMEL −1.37 > −2.5; k_AUC− = 2 ama büyüklük şartı sağlanmadı); ön-uçuş oranı 1.59 ≤ 2.0. → **ÖLDÜR doğrulandı.**
- Görevde verilen sayılar (H05 Δb +1.47, Δ5 +1.23, k 3/3, ΔLA +2.20; H04 Δ5 −0.28; H06 Δb −0.44, Δ5 −1.47) csv ile birebir tutarlı.

Kırmızı bayrak sayısı: **0** (görülmemiş-eşik aşımı yok, plasebo yok, n=3, beklentinin tersi + açıklanamayan mekanizma yok). Sarı/ödünleşim notu: **5** (§1, §2).
Durma kuralı: tur-2 Δ = en iyi TUT'un Δb'si = **+1.47 ≥ +0.5 → tetiklenmedi, sayaç 0/2**.

---

## 1. Ortak S/D/I denetimi (üç kart)

| Kontrol | Bulgu | Durum |
|---|---|---|
| Ön-kayıt (M1) | Kart mtime: H04 2026-12-02 18:04:28, H05 18:05:53, H06 18:06:45, SIRALAMA 18:08:41 (+03) = 15:04–15:08 UTC < ilk koşum `baslangic` (duman) H04 15:38:25, H05 15:39:38, H06 15:41:37 (Colab saati; tur2 kuyruğu 18:35 +03 = 15:35 UTC ile tutarlı) | OK |
| Split | 12/12 tam koşumda (H01 + H04/H05/H06) `onbellek_meta.split_sha256` train `0d5c2a6896…`, val `686b131ab8…`, resmi_val `74b384aeef…` aynı (test anahtarı okunmadı) | OK |
| Değişikliğin devreye girmesi (plasebo) | H04: `egitim_donusumu`'nda `RandAugment` **ve** `ColorJitter(brightness=(0.8, 1.2)…` 3/3 (tek-değişken korunmuş). H05: `img` 384, `onbellek_384`, `kisa_kenar` 384 / `boyut_wh` [512, 384] 3/3; H04/H06/H01'de 256 / [341, 256] → önbellek farkı **yalnız H05 soyunda** (kart ikincil (8)). H06: `ShadesOfGray(p=6)` konfigürasyonda 2 kez (eğitim + değerlendirme) 3/3. Hiçbir varyant H01 ile aynı değil (`d_train_loss_son` H04 +23.7, H05 −4.5; H06 seed farkları sıfırdan ayrık) | OK |
| Tek değişken | Üç kartta `loss la_tau1`, `batch 32` ebeveynle aynı; H04/H06 `img 224`; H05 batch korunmuş (OOM yok, tepe 6 179 MB / 14 913 MB) | OK |
| Ön-uçuş referans kolu | `ebeveyn-h01-onucus` 0.6559 ± 0.0131 (n=2) vs tur-1 `h01-la-kayip-onucus` 0.6562 ± 0.0086 → oturumlar arası fark 0.03 puan (sürüklenme yok; tur-1 tahlil §8.3 önerisi uygulanmış) | OK |
| Seed varyansı | std V/R: H05 0.0050/0.0178 (0.28×), H04 0.0084/0.0178 (0.47×), H06 0.0141/0.0178 (0.79×). Hiçbiri > 2× değil. **Not:** H01'in std'si büyük (s2 0.7766 aykırı) olduğu için eşleştirilmiş Δ'ların std'si de büyük (H05 Δb std 1.34, H04 2.31, H06 3.06) | SARI (güç düşük) |
| Çoklu karşılaştırma / güç | Vs H01 eşleştirilmiş p: H05 Δb 0.197, Δ5 0.133, ΔLA_ref 0.023; H04 0.633; H06 0.827. Bonferroni ×3 ile H05 Δb p≈0.59. **H05 için "anlamlı" kelimesi kullanılamaz**; TUT, ön-kayıtlı Δ-eşikleri + 3/3 yön uyumuyla verildi (ajan kuralı: "küçük n'de tutarlı yön + pratik marj") | SARI |
| Süre | Tam eğitim oranı (vs H01 1 156 s): H04 1 456 s (1.26×), **H05 2 824 s (2.44×)**, **H06 1 950 s (1.69×)**; ön-uçuş epoch oranı: 1.18 / 2.47 / 1.59 | H06 kart taslağı (1.5) aşıldı — not |

---

## 2. H05 — Girdi çözünürlüğü 224 → 384 px (önbellek 256 → 384)

**Ölçüm:** 0.7717 ± 0.0050 (s0/s1/s2 = 0.7682 / 0.7694 / 0.7774), Δb **+1.47** (+1.58 / +2.75 / +0.08), p = 0.197, k = 3/3; Δ5 **+1.23** (+0.47 / +2.17 / +1.05), son-5 0.7493 vs 0.7370.
Seçim iyimserliği değişmedi: en iyi − son5 2.24 ± 0.10 vs 2.00 ± 1.06 puan (std 10× küçüldü). Δ geri-ayar BAcc **+5.27** (0.7070 vs 0.6542; seed +5.95 / +0.63 / +9.23). ΔLA_ref **+2.20** (3/3 pozitif, p = 0.023).
Leaderboard'da baseline'a göre +7.56 (p = 0.0003, n=3) — en yüksek varyant.

### 2a. Kazanç nereden geliyor?
| Ölçüt | H01 | H05 | Δ (puan) | Seed tutarlılığı |
|---|---:|---:|---:|---|
| Makro AUC | 0.9609 | 0.9644 | +0.35 | 2/3 (s1 −0.57) |
| MEL AUC | 0.9054 | 0.9252 | **+1.98** | 2/3 (s1 −0.79) |
| BKL AUC | 0.9418 | 0.9605 | **+1.86** | 3/3 (+2.64 / +0.89 / +2.06) |
| NV AUC | 0.9500 | 0.9572 | +0.72 | 3/3 |
| BCC / AKIEC / DF AUC | 0.980 / 0.980 / 0.971 | 0.976 / 0.971 / 0.962 | −0.32 / −0.89 / −0.86 | karışık |
| Recall BKL | 0.636 | 0.752 | **+11.5** | 3/3 (+12.1 / +9.7 / +12.7) |
| Recall MEL | 0.635 | 0.669 | +3.4 | 2/3 (s1 −3.6) |
| Recall BCC | 0.662 | 0.726 | +6.4 | 2/3 + 1 sıfır |
| Recall NV / VASC | 0.861 / 0.984 | 0.863 / 0.984 | +0.2 / 0 | — |
| Recall AKIEC | 0.755 | 0.741 | −1.4 | 1/3 |
| Recall DF (n=17) | 0.765 | 0.667 | **−9.8** | 1/3 (s2 −29.4) |
| Karışıklık MEL→NV / BKL→MEL / BKL→NV | 19.6 / 13.1 / 11.9 % | 15.3 / 7.7 / 8.3 % | −4.4 / −5.4 / −3.6 | (`hata-kirilim-*.csv`) |
| Karışıklık DF→NV | 5.9 % | 13.7 % | +7.8 | — |
| Acc / ECE / NLL | 0.798 / 0.0846 / 0.6515 | 0.817 / 0.0983 / 0.6522 | +1.93 / +1.37 / +0.06 | ECE 3/3 kötüleşme |

**Okuma:** Kazancın taşıyıcısı **BKL** (recall +11.5, 3/3; AUC +1.86, 3/3) ve ikincil olarak **MEL** (AUC +1.98, MEL→NV kaçışı −4.4; ama s1'de ters). Bu, kartın mekanizma iddiasıyla (Z2: MEL↔NV/BKL ayrışabilirliği, ince ölçekli dermoskopik yapılar) **örtüşüyor**: BKL↔MEL karışıklığı yarıya indi (13.1 → 7.7 %).
Kayıp tarafı küçük sınıflarda (DF −9.8 recall, DF→NV 5.9 → 13.7 %; DF n=17 → bir görüntü = 5.9 puan; s2 tek başına −29.4). Geri-ayar BAcc'ın +5.27 olması (önsel geri eklendiğinde H05 0.707, **baseline 0.696'nın üstünde**; H01'de 0.654 altındaydı)
kazancın karar sınırı kaymasından değil sıralama kalitesinden geldiğinin en güçlü işaretidir — tur 1'de hiçbir kartın üretemediği imza.
**Zayıflık:** makro AUC kazancı (+0.35) bir seed'de negatif ve p = 0.55; "temsil kazancı" etiketi ön-kayıtlı kuralı karşılıyor ama MEL/makro AUC'de seed-güvenli değil. Sağlam olan: BKL AUC/recall (3/3), NV AUC (3/3), ΔLA_ref (3/3).
Alt-grup (yalnız rapor, `hata-kirilim`): rosendahl BAcc 0.631 → 0.695 (+6.4), histo 0.709 → 0.750 (+4.1), vidir_modern 0.801 → 0.826; vidir_molemax 0.732 → 0.687 (−4.5; NV oranı %93, az örnekli azınlıklar), vienna_dias (n=40) 0.789 → 0.600. Lezyon içi tahmin tutarlılığı 68.5 → 70.2 %.

### 2b. Kart beklentisiyle uyum
| Ölçüt | Ön-kayıtlı beklenti | Gözlenen | Uyum |
|---|---|---:|---|
| Δb | +1.0 … +3.0 (merkez +2.0) | +1.47 | aralıkta, merkezin altında |
| Δ5 | +1.0 … +3.0 | +1.23 | aralıkta (alt uç) |
| Δ makro AUC | +0.2 … +0.8 | +0.35 | aralıkta |
| Δ MEL AUC | +0.5 … +2.5 | +1.98 | aralıkta |
| Δ BKL AUC | +0.3 … +1.5 | +1.86 | **üstünde** (İNCELE eşiği tanımlı değil; makro AUC eşiği +2.0'ın çok altında) |
| Δ geri-ayar BAcc | +1.0 … +3.0 | +5.27 | **üstünde** (seed varyansı yüksek: +0.63 … +9.23) |
| ΔLA_ref | +1.7 … +3.7 | +2.20 | aralıkta |
| Süre oranı | 2.5 … 3.2 | 2.44 (tam) / 2.47 (ön-uçuş epoch) | alt sınırın hemen altı (beklenenden ucuz) |
| Görülmemiş eşiği | Δb/Δ5 > +5.0 | max seed Δb +2.75 | aşılmadı |

Ana metrikler literatür çıpasının (Gessert 2020 Tab. 1, B0-224 → B4-380 +2.0, omurga-karışık üst sınır) **altında ve içinde**; "görülmemiş kadar iyi" kaygısı yok. İki ikincil ölçütün (BKL AUC, geri-ayar) aralık üstünde olması bir arıza işareti değil (yön mekanizmayla uyumlu, tavan tanımlı değil) ama K5 ablasyonunda yeniden ölçülmeli.

### 2c. "Çözünürlük" iddiası koşullu — ZORUNLU uyarı
H05 iki şeyi birlikte değiştirdi: (i) ağın gördüğü girdi çözünürlüğü 224 → 384, (ii) önbellek kısa kenarı 256 → 384 (`onbellek_384`; `onbellek_olustur.py` "farklı önbellekle koşulmuş kollar karşılaştırılmaz" kuralına **belgelenmiş tek-kart istisnası**, SIRALAMA Tur 2 şef notu).
RRC (scale 0.08–1.0) küçük kırpmalarda kaynak pikselden büyütme yaptığı için, 224 çıkışlı bir model bile 384'lük önbellekten **daha keskin kırpmalar** görür. Dolayısıyla bugünkü kanıt yalnız şunu destekler:
*"384 px girdi + 384 px önbellek, LA-kayıp ebeveynine göre val-BAcc'ı +1.5 puan (3/3 seed) artırdı."* **"Çözünürlük etkisi" cümlesi, H05 kartının ablasyon (a) önbellek-kontrol kolu** (H01 aynen, `--img 224`, `onbellek_384`, 3 seed, ~1.0 GPU-saat) koşulup
Δ(H05 − kontrol) ayrıştırılmadan makaleye yazılamaz (ön-kayıtlı şart; `orkestrasyon_durumu.md` K4a tur2 kaydı da aynı koşulu yazıyor). Ayrıca kontrol kolu H01 seed'leriyle eşleştirilmeli ki "kaynak ayrıntısı etkisi" Δ(kontrol − H01) de raporlanabilsin.

### 2d. Maliyet (M7, gizlenmez)
Tam eğitim 2 824 s vs 1 156 s = **2.44×** (ön-uçuş epoch oranı 2.47×; ön-kayıtlı ÖLDÜR eşiği 4.0×), tepe GPU belleği 6 179 MB (T4 15 GB'ın %41'i), önbellek +6 GB disk. Ekonomi: +1.47 puan / +0.46 GPU-saat/seed. ECE +1.37 puan (eşik +5'in altında, 3/3 kötüleşme; ort. max güven 0.880 → 0.911 — hafif aşırı güven) — ödünleşim notu.
Tur 3'te H05 ebeveyn olursa **her çocuk kart da 2.44× maliyet taşır** (≈ 47 dk/koşum → kart başına 3 seed ≈ 2.4 GPU-saat + aşamalar).

**Karar: TUT** (ön-kayıtlı kural sağlandı, kırmızı bayrak yok, 3/3 yön + pratik marj) — **notlarla:** (1) vs H01 p = 0.20 → "anlamlı" yazılamaz; s2'de Δb +0.08 (pratikte sıfır); (2) "çözünürlük" iddiası ablasyon (a)'ya bağlı; (3) DF recall −9.8 ve ECE +1.4 ödünleşimi; (4) maliyet 2.44×.
**Öğrenilen:** "384 px girdi (384 önbellekle), LA-kayıp üstüne val-BAcc'ı +1.5 puan (3/3 seed) ve bedava post-hoc LA'yı +2.2 puan (3/3) aştı; kazanç BKL (recall +11.5, AUC +1.9) ve MEL (AUC +2.0) ayrışabilirliğinden geliyor — önsel geri eklendiğinde de korunan ilk temsil kazancı; bedeli ×2.4 eğitim süresi ve DF recall düşüşü."

---

## 3. H04 — RandAugment (m9, renk titreşimi korunarak)

**Ölçüm:** 0.7644 ± 0.0084 (0.7571 / 0.7736 / 0.7624), Δb +0.74 (+0.48 / +3.17 / −1.42), p = 0.633, k = 2/3; **Δ5 −0.28** (−3.83 / +3.42 / −0.42); ΔLA_ref +1.47 (3/3; bilgi); Δ geri-ayar +0.64.
Beklenen aralık Δb 0…+2 → içinde; Δ5 +0.5…+2.5 → **altında**. Mekanik: **ÖLDÜR (Δ5 ≤ 0)**.

**Neden başarısız (ölçülmüş göstergeler):**
- **Eksik uyum (20 ep / sabit lr 1e-4):** train_loss@20 0.414 vs 0.176 (2.3×); epoch 5 val-BAcc 0.670 vs 0.699, epoch 10 0.725 vs 0.741 — artırma öğrenmeyi yavaşlattı; en iyi epoch 17.3 vs 14.3, val NLL min epoch 16 vs 13 (kartın beklediği yönde: aşırı uyum gecikti, val NLL −1.45 puan).
  Ancak kart "en iyi − son5 azalır" bekliyordu; tersine **arttı** (2.00 → 3.02 puan) ve son-5 seed std'si 1.13 → 2.81 puan → geç epoch'lar daha gürültülü; Δb'deki küçük artı seçim şansından ayrılamıyor (mekanik etiket "karar-sınırı/seçim kazancı").
- **Renk ipucu riski (kart karşı-mekanizması) kısmen gözlendi:** MEL AUC −0.81 (**3/3 negatif**: −1.08 / −1.17 / −0.17), MEL recall −3.4, MEL→BKL 6.2 → 8.5 %; çöküş eşiği (−2.5) uzak. DF AUC +1.63 (s0 kaynaklı), makro AUC +0.15 (p ≈ yok).
- Kart P(TUT) ≈ 0.35 ve "Δb ≤ 0 olasılığı ≈ %30" öngörmüştü; sonuç bu öngörüyle uyumlu, **beklenti ihlali değil**.

**Karar: ÖLDÜR.**
**Öğrenilen:** "RandAugment (m9, n=2) LA-kayıp ebeveyni üstünde 20 epoch / sabit lr rejiminde son-5 BAcc'ı artırmadı (Δ5 −0.3; Δb +0.7, p=0.63); eğitim kaybı 2.3× yüksek kaldı (eksik uyum) ve MEL AUC 3/3 seed'de düştü (−0.8) — fotometrik bozulmaların melanom renk ipucunu zayıflattığıyla tutarlı."

---

## 4. H06 — Shades of Gray (p=6) renk sabitliği

**Ölçüm:** 0.7526 ± 0.0141 (0.7642 / 0.7566 / 0.7370), **Δb −0.44** (+1.18 / +1.47 / −3.96), p = 0.827, k = 2/3; **Δ5 −1.47** (−2.62 / +1.19 / −2.98); ΔLA_ref +0.29; Δ geri-ayar +0.62.
Beklenen Δb −1…+2 (merkez +0.4) → içinde (alt yarı); Δ5 −1…+1.5 → **altında**. Mekanik: **ÖLDÜR** (iki tetik).

**Neden başarısız:**
- **Erken aşırı uyum:** val NLL min epoch 10.7 vs 13.0, val NLL +2.79 puan, ECE +1.21 (3/3 kötüleşme), en iyi − son5 3.03 vs 2.00. Epoch 5'te önde (0.715 vs 0.699) ama epoch 15–20'de geride (son-5 0.722 vs 0.737).
- **Renk ipucu kaybı:** MEL AUC −1.37 (**3/3 negatif**: −0.88 / −2.39 / −0.85), NV→MEL 7.6 → 10.4 %; kartın "renk ipucu kısmen bozulabilir" riski gerçekleşti.
- **Birincil mekanizma testi (alt-grup) iç val'de tutmadı:** rosendahl BAcc 0.631 → 0.623 (−0.8; beklenen 0…+3), histo 0.709 → 0.679 (−2.9; beklenen 0…+2). Kaynaklar arası aralık (molemax/modern/rosendahl) 0.170 → 0.158 — daralma vidir_modern'in düşmesinden (0.801 → 0.766), rosendahl'ın yükselmesinden değil.
  Lezyon içi tahmin tutarlılığı da düştü (68.5 → 62.1 %). Kartın kendi uyarısı (iç val train ile aynı kaynak karışımı; asıl kazanç dış-kaynak test görüntülerinde olabilir) **iç val'de sınanamaz** — K5 test iç/dış kırılımı yalnız kazanan için yapılacağından bu soru açık kalır (makalede "sınanmadı" olarak yazılmalı, "işe yaramadı" değil, dış kaynak için).
- Maliyet: tam eğitim 1.69× (kart taslağı ≤ 1.5 ve kart bütçesindeki "≈ ebeveyn" beklentisi aşıldı; SoG'nin Colab 2 CPU çekirdeğindeki görüntü-başı maliyeti) — ÖLDÜR'ü değiştirmez, bütçe tahmin hatası olarak not.

**Karar: ÖLDÜR.**
**Öğrenilen:** "Shades of Gray (p=6) renk sabitliği LA-kayıp üstünde iç val-BAcc'ı artırmadı (Δb −0.4, Δ5 −1.5); MEL AUC 3/3 seed'de düştü (−1.4), aşırı uyum ~2 epoch erkene kaydı ve hedeflenen kaynak alt-grubu (rosendahl) iyileşmedi; dış-kaynak etkisi iç val'de ölçülemedi."

---

## 5. Ön-uçuş → tam koşum sıralama tersinmesi

| Varyant | Ön-uçuş (3 ep, n=2) | Ön-uçuş Δ vs `ebeveyn-h01-onucus` 0.6559 | Ön-uçuş sırası | Tam Δb vs H01 | Tam sıra |
|---|---:|---:|:---:|---:|:---:|
| H06 SoG | 0.7062 ± 0.0019 | **+5.03** | 1 | −0.44 | 3 |
| H05 384 | 0.6873 ± 0.0146 | +3.14 | 2 | **+1.47** | 1 |
| H04 RA | 0.6443 ± 0.0169 | −1.16 | 3 | +0.74 | 2 |

Spearman ρ (3 öğe) = −0.5; işaret uyumu 1/3 (yalnız H05 her iki aşamada pozitif). Tam eğitim eğrisi (hata-kirilim `dinamik_egri`) tersinmeyi açıklıyor:
ön-uçuş **erken yakınsama hızını** ölçüyor — SoG ilk epoch'larda öğrenmeyi hızlandırıp erken aşırı uyuyor (NLL min ep 10.7), RandAugment yavaşlatıp geç toparlıyor (ep 5'te −3.0, ep 20'de −0.7), H05 her iki dönemde önde (ep 5 0.738 vs 0.699).

**Ön-uçuş kapısının sınırlılığı için anlamı:**
1. Tur-1 tahlil §6b önerisi (ön-uçuş yalnız sağlık kapısı; ΔLA/yön kapısı karar gücü taşımaz) **ampirik olarak doğrulandı**: 3 epoch / n=2 sıralaması tam-eğitim sıralamasını tahmin etmedi; yalnız H06'nın ön-uçuş üstünlüğü 5 puanlık **yanlış pozitif** üretti.
2. Bu nedenle ön-uçuş sonucu **hiçbir zaman** kart önceliklendirme, budama veya "erken TUT" için kullanılmamalı; `yon_vs` toleransları (−0.04/−0.06) doğru tasarlanmış (H04 −1.16 ile geçti ve tam eğitimde ÖLDÜR'ü kendi kuralı verdi — ön-uçuş onu yanlışlıkla elemedi).
3. Düzenlileştirici (artırma, renk normalizasyonu, ileride cosine/EMA, etiket yumuşatma) kartlar için ön-uçuş Δ'sı **sistematik olarak yanlı** olacaktır (düzenlileştirme erken epoch'ta cezalandırır ya da hızlandırıp geç cezalandırır). Tur 3+ kart taslaklarında `tavan` ön-uçuş kapısı bu tür kartlar için "yalnız uyarı" olarak kalmalı.
4. Ön-uçuşun gerçek katkısı korunuyor: süre oranı (H05 2.47 / H06 1.59 — H06'nın tam-eğitim süre aşımını önceden gösterdi), OOM/bellek, sonluluk, tek-değişken log denetimi.

---

## 6. Tur 2'nin bilimsel sonucu (makale tablosu için)

| Müdahale (H01 üstüne) | Δb | Δ5 | ΔAUC makro | ΔMEL AUC | Δ geri-ayar | ΔLA_ref | Süre | Karar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Çözünürlük 384 (+önbellek 384) — H05 | +1.47 | +1.23 | +0.35 | +1.98 | +5.27 | +2.20 | 2.44× | TUT |
| RandAugment m9 — H04 | +0.74 | −0.28 | +0.15 | −0.81 | +0.64 | +1.47 | 1.26× | ÖLDÜR |
| Shades of Gray p=6 — H06 | −0.44 | −1.47 | −0.06 | −1.37 | +0.62 | +0.29 | 1.69× | ÖLDÜR |

**Ana mesaj:** Tur 1'in sonucunu ("dengeli loss ekseninde ek kazanç yok; kalan kütle temsil") doğruluyor: üç temsil müdahalesinden yalnız **girdi ayrıntısını artıran** (H05) post-hoc LA'yı ≥ +1 geçti ve önsel geri eklendiğinde de baseline'ın üstünde kalan ilk model oldu.
**Renk alanına dokunan iki müdahale** (RandAugment'ın fotometrik işlemleri, SoG) MEL AUC'yi 3/3 seed'de düşürdü → bu veri/omurga rejiminde melanom ayrımı renk ipucuna dayanıyor; konu başlığındaki "güçlü augmentation" bu haliyle (renk dahil) **katkı vermedi** — başarısız denemeler tablosunun çekirdek satırı.

---

## 7. Tur 3 önerisi (hipotez-tasarimcisi K4a'ya girdi)

### 7a. Ebeveyn: **H05** (`h05-cozunurluk-384`; 0.7717 ± 0.0050; runs `20261202-174254/183059/191806`)
SIRALAMA Tur 2 kuralı ("sonraki ebeveyn = en yüksek Δb'li TUT") ile **sapmasız** uyumlu — tek TUT. H06 kartının koşullu maddesi gereği H06 tur 3'te koşulmaz (ölü kart; H06b ancak yeni gerekçeyle).

### 7b. Zorunlu (tur 3'ün ilk işi): H05 ablasyon (a) önbellek-kontrol kolu
`h01-la-kayip` aynen + `--onbellek onbellek_384` (`--img 224`), seed 0/1/2, H01 ile eşleştirilmiş → Δ(kontrol − H01) = kaynak ayrıntısı, Δ(H05 − kontrol) = çözünürlük. ~1.0 GPU-saat (224 px → ebeveyn hızında + RRC kaynağı büyük).
Bu bir "hipotez kartı" değil, H05'in ön-kayıtlı ablasyonudur; ama ebeveyn H05'in tur-3 çocuklarının yorumu (ör. "384'te X") bundan bağımsız olduğu için paralel koşulabilir. Sonuç Δ(H05 − kontrol) ≤ +0.5 çıkarsa makaledeki etiket "çözünürlük" değil **"yüksek-ayrıntılı kaynak önbellek / kırpma kaynağı"** olur — K5 tez cümlesini doğrudan etkiler.

### 7c. Güç artırma (önerilir): H05 ve H01 için seed 3,4
H05 vs H01 p = 0.20 ve s2 Δb +0.08; K5'te "≥ 3 seed istatistik" ve konu.md "mümkünse 5 seed" hedefi için iki kolda seed 3,4 (H05 ≈ 1.6 + H01 ≈ 0.65 GPU-saat). Tur 3 çocukları da n=5 eşleştirmeye hazır olur.

### 7d. Tur-3 kart adayları (H05 üstüne tek değişken; maliyet her biri ≈ 2.4–3 GPU-saat)
| Öncelik | Aday | Gerekçe (ölçülmüş) | Not |
|---|---|---|---|
| 1 | **Cosine lr (tek değişken, EMA'sız)** | Z3 seçim gürültüsü hâlâ 2.2 puan (H05 en iyi − son5); H04 eksik-uyumu sabit lr'ye işaret ediyor; val NLL min ep 14 sonra yükseliyor | SIRALAMA Tur 2 notu: Δ5 cosine'de mekanik şişer → kart **son-epoch** kuralıyla ön-kayıt yazmalı |
| 2 | **Yalnız-geometrik RandAugment (H04b)** | H04'te MEL AUC kaybı fotometrik işlemlerle tutarlı; geometrik değişmezlik (lezyon tutarlılığı ~%70) hâlâ hedef | H04 kartının "kaybederse" maddesinde öngörülmüş; konu başlığının "augmentation" ayağını renk-dışı sınar. Eksik-uyum riski sürüyor (20 ep) |
| 3 | Metadata füzyonu (yaş/lokasyon, A6) | MEL hâlâ en büyük kayıp kalemi (→NV 15.3 %); kod maliyeti var | Tur 1'den beri ertelenen aday |
| — | DF izleme | H05'te DF recall −9.8 / DF→NV 13.7 % (n=17) | Ayrı kart değil; tur-3 kartlarına ikincil ölçüt olarak DF recall + DF→NV satırı eklenmeli |

Tur 3'e **alınmaması** önerilenler: SoG ve fotometrik artırma varyantları (iki bağımsız kanıt: MEL AUC 3/3 düşüş), A5 kayıp varyantları (tur 1), H04+H06 birleşimi (ikisi de TUT değil → SIRALAMA birleşim kuralı izin vermez).

---

## 8. Bütçe ve durma kuralı

- **Harcanan:** ~15.4 / 60 GPU-saat (günlük: tur 2 ~4.9 + tur 2b ~1.7). Kalan ~44.6 GPU-saat, 4 tur (tur payı ≈ 11.2).
- **Durma kuralı:** tur 2 Δ = +1.47 → tetiklenmedi, **sayaç 0/2**. Uyarı: H05 ebeveyniyle çocuk kartların beklenen etkisi çıpada +0…+2 bandında ve seed-eşleştirilmiş Δ std'si ~1.3 puan → iki zayıf tur üst üste K5'e erken geçiş senaryosu tur 1'dekinden daha olası.
- **Tur-3 tahmini:** ablasyon (a) 1.0 + seed 3,4 (H05+H01) 2.25 + 2 kart × ~2.8 ≈ **8.9 GPU-saat** (UZAT'sız) — tur payı içinde; UZAT gerekirse kart başına +1.6.
  H05 soyu kart başına ~2.4× maliyet taşıdığı için 4 turda en fazla ~8–10 tam kart koşulabilir; K5 için (test yeniden-eğitimleri, ablasyon (b) 320 px, (c) çapraz değerlendirme) ≥ 8 GPU-saat ayrılmalı.

---

## 9. Bulunan tutarsızlıklar (bilgi; hiçbiri kararı değiştirmiyor)

1. **Süre oranı tanımı karışık raporlanıyor (günlük + orkestrasyon):** H04 "1.18×" = ön-uçuş epoch oranı (tam 1.26×); H05 "2.47×" = ön-uçuş epoch oranı (tam **2.44×**); H06 "1.69×" = **tam** eğitim oranı (ön-uçuş 1.59×). Makale/tabloda tek tanım (tam eğitim `egitim_sure_sn` oranı) kullanılmalı; bu tahlilde ikisi ayrı yazıldı.
2. **İddia etiketi adlandırması:** günlük H05'i "TUT (eğitim-zamanı katkı)" diye yazmış. Bu tur-1 etiketidir (ΔLA ≥ +1.0 ve ≥2/3 pozitif) ve sağlanıyor (+2.20, 3/3); tur-2 ön-kayıtlı etiketi ise "temsil kazancı" (o da sağlanıyor). İkisi de doğru ama **"çözünürlük" ile karıştırılmamalı** (§2c).
3. **Ikincil metrik kaynak farkı:** `tur2-ikincil.csv` (metrics.json) ile `hata-kirilim-*.csv` (val_pred yeniden hesabı) arasında makro AUC 4. ondalıkta (H05 0.96440 vs 0.96450; H01 0.96090 vs 0.96094) ve **NLL 3. ondalıkta** (H05 0.6522 vs 0.6466; H01 0.6515 vs 0.6488; H04 0.6370 vs 0.6344) farklı — tur-1'deki yuvarlama notunun NLL'de daha büyük görünen hâli; karar etkisi yok, ama makalede NLL tek kaynaktan alınmalı.
4. **Leaderboard p sütunu baseline'a göre:** tur-2 kartlarının karar karşılaştırması H01'e göredir; H05'in leaderboard p'si (0.0003) H01'e karşı **değil** — makalede H05 vs H01 için p = 0.20 (bu tahlil) kullanılmalı. Leaderboard H04'ü (ÖLDÜR) H01'in üstünde #2 gösteriyor; leaderboard karar tablosu değildir.
5. `orkestrasyon_durumu.md` "Sıradaki adım" bölümü K3'te kalmış (bayat); K4 tur 3'e güncellenmeli.

## 10. Orkestratöre devir notları
1. Kart Sonuç bölümleri dolduruldu (H04 ÖLDÜR, H05 TUT-notlu, H06 ÖLDÜR); ön-kayıtlı bölümlere dokunulmadı.
2. Günlük: tur-2 satırları mevcut; başarısız denemeler tablosu için H04/H06 "Öğrenilen" cümleleri §3/§4'ten alınabilir; süre oranı sütunu tek tanıma çekilmeli (§9.1).
3. `SIRALAMA.md` Tur 3 bölümü: ebeveyn H05 (kural-uyumlu), ablasyon (a) zorunlu ön koşul, seed 3,4 önerisi, ön-uçuşun karar kapısı olmadığı notu (§5).
