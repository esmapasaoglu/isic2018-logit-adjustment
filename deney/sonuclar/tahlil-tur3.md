# Tur 3 Tahlili — Konu 3.4 ISIC 2018 T3 (K4c, deney-tahlilci mod 2)

*2026-12-03 · ebeveyn: `h05-cozunurluk-384` (0.7717 ± 0.0050, n=3; runs `20261202-174254/183059/191806_h05-cozunurluk-384_s{0,1,2}`) · metrik `val_bacc` (max, en iyi val-BAcc epoch'u) · split: iç val (1 504). Test açılmadı, `test_` anahtarlarına bakılmadı.*

**Girdiler:** `hipotezler/H07.md`, `H08.md`, `H05.md`, `SIRALAMA.md` Tur 3 (ön-kayıtlı kurallar, A(a) E1/E2/E3 okuma kuralı); `sonuclar/tur3-ikincil.csv` (`scripts/tur3_ikincil.py`, referans H05; A(a) bölümünde H01 ve H05); `sonuclar/leaderboard.md`;
`hata-kirilim-{h07-cosine-lr,h05-abl-a-onbellek384-img224,h05-cozunurluk-384,h01-la-kayip}.csv`; `sonuclar/beklenti-tur3-asama2.md`; `gunluk/deney-gunlugu.md`; `orkestrasyon_durumu.md`.
Salt-okuma S/D/I denetimi için de okundu (sayı kaynağı değil): `runs/*/{rakip_config.json,metrics.json,gecmis.csv,bellek_meta.json}`, `scripts/onbellek_olustur.py`, `scripts/rakip_kos.py` (`artirma_standart`, `degerlendirme_donusumu`), `rakip/KURULUM.md` §3.
**Geçerli tam koşumlar (6):** A(a) `20261203-002821/005157/011449_h05-abl-a-onbellek384-img224_s{0,1,2}`, H07 `20261203-013729/022606/031340_h07-cosine-lr_s{0,1,2}` (Tesla T4, kuyruk `tur3-v2`). H08: yalnız ön-uçuş `20261202-233035/234426_h08-geometrik-ra-onucus_s{0,1}`.
**p-değerleri:** tahlilcinin `tur3-ikincil.csv` seed-başı Δ satırlarından hesapladığı eşleştirilmiş t-testi (n=3, df=2, düzeltmesiz). H07 Δb için csv'deki mekanik p (0.152) ile aynı. Bütün Δ'lar **puan** cinsinden (×100).

---

## 0. Özet karar tablosu

| Kalem | ort ± std (n=3) | Δb (seed) | p | Δ5 (seed) | k | ΔAUC makro / ΔMEL / ΔBKL | Mekanik kural | **Tahlil kararı** |
|---|---|---:|---:|---:|---:|---|---|---|
| H07 cosine lr (vs H05) | 0.7646 ± 0.0064 | **−0.71** (−0.13 / −1.21 / −0.78) | 0.152 | **−1.03** (−1.73 / −0.09 / −1.27) | 0/3 | −0.26 / −1.41 / −0.07 | ÖLDÜR (Δb ≤ +0.5, Δ5 ≤ 0) | **ÖLDÜR** |
| H08 geometrik RA (vs H05) | tam koşum yok (ön-uçuş 0.6893, n=2) | — | — | — | — | — | ÖLDÜR (ön-uçuş epoch süresi 1.516× > 1.5×) | **ÖLDÜR (bütçe; etkinlik ölçülmedi)** |
| A(a) önbellek-kontrol kolu (H05 ablasyonu; karar üretmez) | **0.7798 ± 0.0105** | Δ_kaynak (K − H01) **+2.28** (+2.97 / +2.63 / +1.24), p = 0.050; Δ_çöz (H05 − K) **−0.81** (−1.38 / +0.12 / −1.15), p = 0.225 | — | Δ_kaynak son-5 +1.14; Δ_çöz son-5 +0.09 | k_çöz 1/3 | Δ_çöz: +0.12 / **+1.73** / **+2.11** | E2 | **E2 "kaynak ayrıntısı" doğrulandı** (+ "K > H05" notu) |

**Mekanik kararların doğrulaması (csv'den ve runs/'dan yeniden okundu):**
- **H07:** Δb = −0.0071 ≤ +0.005 ✓ ve Δ5 = −0.0103 ≤ 0 ✓ (iki bağımsız tetik); k = 0/3; TUT ayağı Δ5b = −3.27 (< 0). İNCELE yok (Δb, Δ5, Δ5b tavanların çok altında; max val_bacc 0.7696 < 0.84). AUC çöküşü yok: ΔAUC −0.26 > −1.0 (k_AUC− = 2, ama büyüklük şartı sağlanmıyor), ΔMEL −1.41 > −2.5. Ön-uçuş epoch oranı 0.996, tam eğitim oranı 1.007. → **ÖLDÜR doğrulandı.**
- **H08:** `metrics.json` `epoch_sure_ort_sn` değerleri H08 268.28 / 266.35 → **267.3**, `ebeveyn-h05-onucus` 176.93 / 175.59 → **176.3**. Oran **1.516 > 1.5** ✓. Kapı dosyası "1.50 > 1.5" diyor; bu, kuyruk duvar-saati toplamından (821.0 / 545.9 = 1.504) hesaplanıp yuvarlanmış değer. Her iki tanımda da eşik aşılıyor. Kartın ön-kayıtlı tanımı `epoch_sure_ort_sn`'dir. Kararın sınırda olmadığını gösteren ek ölçüm: ilk epoch ısınmasını dışarıda bırakan kararlı-durum epoch'ları (`gecmis.csv` ep 2–3) H08 için 245.3 / 245.6 / 241.9 / 242.5 s, ebeveyn için 152.8 / 150.4 / 151.4 / 149.8 s. Bu oran ≈ **1.61×**. → **ÖLDÜR (bütçe) doğrulandı. Eşik gevşetilmedi.**
- **A(a):** E2 koşulu Δ_çöz −0.81 ≤ +0.5 ✓ ve Δ_kaynak +2.28 ≥ +1.0 ✓. E1 koşulu sağlanmıyor (Δ_çöz < +1.0, k_çöz 1/3). SIRALAMA'daki "K > H05" alt maddesi de tetikleniyor (Δ_çöz < 0, k_çöz 1/3 ≤ 1/3). Toplam kontrolü: +2.28 + (−0.81) = +1.47 = H05 − H01 ✓. Sağlık kontrolleri: `img` 224 ve `onbellek_meta.kisa_kenar` 384 / [512, 384] 3/3; split sha256 (train `0d5c2a6896…`, val `686b131ab8…`) H01 ile aynı; tam eğitim süre oranı vs H01 **1.18** (sağlık aralığı 0.9–1.6) ve vs H05 **0.48** (< 0.8, yani 384 sızmamış); val_bacc ∈ [0.62, 0.84]; tepe GPU belleği 2 155 MB (H05 6 179 MB; 384 px yok). → **E2 doğrulandı.**
- Görevde verilen sayılar (H07 Δb −0.71, Δ5 −1.03, k 0/3; H08 267.3 / 176.3 = 1.516; A(a) 0.7798 ± 0.0105, kaynak +2.28, çözünürlük −0.81) csv ve runs ile birebir tutarlı.

**Kırmızı bayrak sayısı: 0.** Görülmemiş-eşik aşımı yok. Plasebo bulgusu yok (H07 lr eğrisi doğru; A(a)'da 224 / 384-önbellek damgası doğru). n=3. Sarı/ödünleşim notu: **6** (§1, §2, §3, §4).
**Durma kuralı:** tur 3'te TUT yok, dolayısıyla **sayaç 1/2**. A(a) ve güç uzatması kurala göre sayılmaz (SIRALAMA Tur 3).

---

## 1. Ortak S/D/I denetimi

| Kontrol | Bulgu | Durum |
|---|---|---|
| Ön-kayıt (M1) | Dosya mtime'ları (+03): H07.md 2026-12-03 01:12:16, H08.md 01:13:25, SIRALAMA.md 01:17:08. UTC karşılıkları 22:12 / 22:13 / 22:17 UTC (2026-12-02). İlk koşum `baslangic` değerleri (Colab, UTC): A(a) duman 22:39:06, H07 duman 22:40:24, H08 duman 22:42:17. Hepsi mtime'dan sonra. **Not:** bu tahlilde kartların Sonuç bölümleri dolduruluyor ve mtime değişecek. M1 kanıtı olarak yukarıdaki değerler kayda geçirildi. | OK |
| Split | 6/6 tam koşumda split sha256 H01/H05 ile aynı | OK |
| Değişikliğin devreye girmesi | H07: `gecmis.csv` lr sütunu 3/3 seed'de ep1 1.000e-04, ep2 9.939e-05, ep10 5.824e-05, ep20 1.609e-06. Kartın plasebo değerleri (9.94e-05 / 5.82e-05 / 1.61e-06) tutuyor. `zamanlayici cosine`, `img` 384, önbellek 384. A(a): `img` 224, önbellek 384. `egitim_donusumu` ve `degerlendirme_donusumu` dizgeleri H01 ile birebir aynı, yani tek fark önbellek. H08 ön-uçuş: `RandAugment` altında tam olarak Rotate/ShearX/ShearY/TranslateXRel/TranslateYRel var, ardından ColorJitter. | OK |
| Tek değişken | H07: loss `la_tau1`, aug `standart`, sampler `yok`, b32 ebeveynle aynı. A(a): H01 komutu + `--onbellek onbellek_384` | OK |
| Ön-uçuş referans kolu / oturum sürüklenmesi | `ebeveyn-h05-onucus` (tur3 VM) 0.6805 ± 0.0238 ile tur-2 `h05-cozunurluk-384-onucus` 0.6873 ± 0.0146 arasındaki fark −0.68 puan (n=2, ön-uçuş gürültüsü içinde). A(a) ön-uçuşu 0.6740, H01 ön-uçuşları 0.6559 / 0.6562 → tam eğitimdeki Δ_kaynak ile aynı yönde (+1.8). **A(a) ile H01 farklı Colab oturumlarında koşuldu** (12-03 ve 12-02). Oturum sürüklenmesi tur3b'deki H01 s3,s4 ile sınanacak (§7). | SARI (beklemede) |
| Seed varyansı | std V/R: H07 0.0064 / 0.0050 (1.28×), A(a) 0.0105 / H05 0.0050 (2.10×). A(a)'nın varyansı H01'e yakın (0.0178). Bu, 224 px soyunun özelliği. | A(a) için not |
| Beklenti uyumu | H07: Δb −0.71 ön-kayıtlı aralığın (−0.5 … +1.5) hemen altında. **Δ5 −1.03, beklenen +1.0 … +3.0 aralığının tersi yönde** (bkz. §3, mekanizma ölçüldü). A(a): Δ_kaynak +2.28, beklenen −0.5 … +1.0 aralığının **üstünde**. Δ_çöz −0.81, beklenen +0.5 … +2.0 aralığının **altında**. İkisi de ön-kayıtlı mekanizma tahmininin dışında (§2c'de tartışılıyor). | SARI |
| Süre (tek tanım: tam eğitim oranı) | H07 2 842 s / 2 824 s = 1.007. A(a) 1 365 s / H01 1 156 s = 1.18, / H05 = 0.48. H08 tam koşum yok (kararlı-durum epoch oranı 1.61 → 20 ep ≈ 1.36 sa/seed tahmini, kartın 0.78–0.90 tahmininin üstünde) | not |

---

## 2. A(a) — Önbellek-kontrol kolu (H05 ablasyonu) ve H05 yorumunun değişmesi

**Ölçüm:** K = `h05-abl-a-onbellek384-img224` için s0/s1/s2 = 0.7820 / 0.7683 / 0.7890, ort **0.7798 ± 0.0105**. Karşılaştırma: H01 0.7570 ± 0.0178, H05 0.7717 ± 0.0050. Leaderboard'da baseline'a göre +8.37 (p = 0.0018) ile #1.
Son-5: K 0.7484, H01 0.7370, H05 0.7493. En iyi − son5: K **3.13**, H01 2.00, H05 2.24. Geri-ayar BAcc: K 0.7065, H01 0.6542, H05 0.7070. ECE: K 0.0810, H01 0.0846, H05 0.0983.

### 2a. Ayrıştırma tablosu (H01 → K → H05)

| Ölçüt | Δ_kaynak (K − H01): 256 → 384 önbellek, 224 girdi | Δ_çöz (H05 − K): 224 → 384 girdi, 384 önbellek | Kaynak |
|---|---:|---:|---|
| val BAcc (en iyi epoch) | **+2.28** (3/3; p = 0.050) | **−0.81** (1/3; p = 0.23) | tur3-ikincil |
| son-5 BAcc | +1.14 (2/3) | +0.09 (1/3) | tur3-ikincil |
| makro AUC | +0.23 | +0.12 | tur3-ikincil |
| MEL AUC | +0.25 | **+1.73** (3/3; p = 0.088) | tur3-ikincil |
| BKL AUC | −0.25 | **+2.11** (3/3; p = 0.021) | tur3-ikincil |
| AKIEC AUC | +0.72 (3/3) | **−1.61** (3/3) | hata-kirilim (auc_ovr) |
| DF AUC (n=17) | +0.88 | **−1.74** (2/3) | hata-kirilim |
| Geri-ayar BAcc | **+5.23** (3/3) | +0.04 | tur3-ikincil |
| ECE | −0.36 | **+1.73** (3/3) | tur3-ikincil |
| Recall AKIEC (n=49) / BCC (n=78) | **+9.52 / +6.84** | **−10.88** / −0.43 | hata-kirilim |
| Recall BKL (n=165) / MEL (n=168) | +1.61 / +0.40 | **+9.90 / +2.98** | hata-kirilim |
| Recall DF (n=17) / NV / VASC | −1.96 / −0.47 / 0 | **−7.84** / +0.63 / 0 | hata-kirilim |
| MEL→NV / BKL→MEL / DF→NV | +1.19 / +0.20 / −1.96 | **−5.55 / −5.65 / +9.80** | hata-kirilim |

Kontrol: BAcc, 7 sınıf recall'unun ortalamasıdır. Δ_kaynak recall toplamı +15.94 / 7 = +2.28 ✓. Δ_çöz recall toplamı −5.64 / 7 = −0.81 ✓.

### 2b. H05'in yorumu nasıl değişiyor

1. **H05'in BAcc kazancı (+1.47 vs H01) 384 px girdiden gelmiyor.** Kazancın tamamı, hatta fazlası (+2.28), önbelleğin 256'dan 384'e çıkmasından ve ağa yine 224 px verilmesinden geliyor. 384 girdi bu önbellekte BAcc'ye katkısız: en iyi epoch'ta −0.81 (1/3), son-5'te +0.09. Bu yüzden makaledeki etiket **"yüksek-ayrıntılı kaynak önbellek / kırpma kaynağı"** olmalı. "Çözünürlük etkisi" cümlesi yazılamaz (SIRALAMA E2).
2. **İki bileşen farklı sınıflarda çalışıyor:**
   - *Kaynak ayrıntısı* (K − H01) keratinosit sınıflarının recall'unu artırıyor (AKIEC +9.5, BCC +6.8; AUC'de AKIEC +0.72 3/3) ve önsel-bağımsız ölçütü belirgin biçimde yükseltiyor (geri-ayar +5.23, 3/3). Tur-2'de H05'e yazılan "önsel geri eklendiğinde de korunan temsil kazancı" imzasının (geri-ayar +5.27) **neredeyse tamamı bu bileşene ait** (+5.23 / +0.04).
   - *384 girdi* (H05 − K) MEL/BKL sıralamasını iyileştiriyor (AUC +1.73 / +2.11, 3/3; BKL→MEL −5.7, MEL→NV −5.6). Tur-2'de H05 için yazılan "Z2 mekanizması (MEL↔NV/BKL ince yapılar)" bu bileşende gerçekten görülüyor. Ama **AKIEC (AUC −1.61, 3/3; recall −10.9) ve DF (AUC −1.74; recall −7.8, DF→NV +9.8)** sıralaması bozuluyor ve kalibrasyon kötüleşiyor (ECE +1.73, 3/3).
3. **384 girdinin AUC katkısı BAcc'ye neden yansımıyor?** Bu bir eşik/operasyon noktası sorunu değil, **sınıflar arası bir ödünleşim**. BAcc yedi sınıfı eşit ağırlıkla ortalar. BKL (+9.90/7 = +1.41 puan) ve MEL (+0.43) kazancı, AKIEC (−1.55) ve DF (−1.12) kaybıyla siliniyor. AUC tarafında da aynı tablo var: makro AUC'deki +0.12, MEL/BKL artılarının AKIEC/DF eksileriyle neredeyse sıfırlanmasından geliyor. DF n=17 olduğundan bir DF görüntüsü recall'da 5.9, BAcc'de 0.84 puan ediyor. Δ_çöz'ün BAcc tarafı yaklaşık bir DF görüntüsü kadar ve seed gürültüsünün içinde (p = 0.23).
   Olası açıklama **(hipotez, ölçülmedi)**: 224'te ön-eğitilmiş B0, 384'te lezyonun daha küçük bir kesrini alıcı alan içinde görüyor. Bu, ince doku sınıflarına (MEL/BKL) yararken global şekil ve bağlam ipucuna dayanan ve eğitimde en az örneğe sahip iki sınıfa (DF, AKIEC) zarar veriyor olabilir. Sınaması için H05 ablasyon (c) çapraz değerlendirme ve (b) 320 px uygun (§2d).
4. **Ödünleşim notu:** K, H05'ten en iyi-epoch BAcc'de +0.81 yüksek. Ama son-5'te eşit (0.7484 / 0.7493) ve seçim iyimserliği daha büyük (3.13 / 2.24). Seed std'si de 2.1× (1.05 / 0.50). Yani "K > H05" ifadesi seçim kuralına bağlı. Sağlam ifade şu: **"K, H05'in BAcc'sine H05 süresinin 0.48×'inde ulaşıyor."**

### 2c. 256 ve 384 önbellek arasındaki tek fark ve olası mekanizmalar

`scripts/onbellek_olustur.py` iki önbelleği **tek bir parametreyle** ayırıyor: `--kisa-kenar` (256 / 384). Her ikisinde 600×450 kaynak `hedef_boyut` ile ölçeklenip `PIL.Image.resize(..., BICUBIC)` ile küçültülüyor (PIL küçültmede antialias uygular; meta: "PIL.BICUBIC (antialias)") ve uint8 memmap olarak saklanıyor. JPEG yeniden sıkıştırması yok.
`rakip_kos.py` önbellek satırını `Image.fromarray` ile PIL'e çeviriyor. Sonraki hat iki kolda bit-bit aynı (rakip_config dizgeleriyle doğrulandı):
eğitimde `RandomResizedCropAndInterpolation(224, scale=(0.08,1.0), ratio=(3/4,4/3), bicubic)` → h/v flip → ColorJitter 0.2; değerlendirmede `Resize((224,224), bicubic, antialias=True)` (squash, crop_pct 1.0).
Bu tek parametre farkı aşağı akışta şu somut farklara yol açıyor:

| # | Fark | 256 önbellek (H01, baseline, H02–H04, H06) | 384 önbellek (K, H05, H07, H08) | Orijinal 600×450 (rakip protokolü) |
|---|---|---|---|---|
| F1 | Önbellek boyutu (alan) | 341×256 (87 296 px²) | 512×384 (196 608 px²) | 600×450 (270 000 px²) |
| F2 | RRC kırpmasının 224'e **büyütüldüğü** alan oranı eşiği (kare kırpma için 224²/alan) | s < 0.575 | s < 0.255 | s < 0.186 |
| F3 | Büyütülen kırpmaların payı (s ~ U[0.08, 1], yaklaşık) | ≈ %54 (KURULUM §3 #5: "~%54") | ≈ %19 | ≈ %12 (KURULUM) |
| F4 | En küçük kırpmada (s = 0.08) kaynak kenarı ve büyütme katsayısı | ≈ 84 px → **2.68×** | ≈ 125 px → **1.79×** | ≈ 147 px → 1.52× |
| F5 | Değerlendirme yolu (iki aşamalı bicubic, ikisi de antialias'lı küçültme) | 600×450 → 341×256 → 224×224 | 600×450 → 512×384 → 224×224 | 600×450 → 224×224 |
| F6 | En-boy oranı | 1.332 (341 yuvarlaması) | 1.333 | 1.333 |
| F7 | CPU yükü (bellek okuma + büyük kaynaktan RRC) | 147 img/s (H01) | 122–127 img/s (K) → tam süre 1.18× | — |

Bu farklardan çıkan **olası mekanizmalar** ve her birini ayıracak deney:
- **M1: Küçük kırpmalarda büyütme bulanıklığı (eğitim artırma kalitesi; F2–F4).** 256 önbellekte kırpmaların yaklaşık yarısı, ince yapıları (pigment ağı, BCC'nin dallanan damarları, AKIEC'in yüzey pulları ve "çilek" deseni) en fazla 2.7× büyütülmüş, bulanık hâlleriyle gösteriyor. 384 önbellekte bu pay ≈ %19'a ve en fazla 1.8×'e iniyor. Eldeki en uyumlu açıklama bu. KURULUM §3 #5 bu etkinin yönünü (−) önceden yazmıştı; büyüklüğü ("küçük") ise yanlış tahmin edilmiş. Kazancın AKIEC/BCC'de toplanması doku sınıflarıyla uyumlu ama mekanizmanın kanıtı değil.
  **Ayıran deney:** `--rrc-olcek 0.575,1.0` ile iki kol, biri 256 diğeri 384 önbellekle. Bu ölçekte iki önbellekte de büyütme olmaz. Fark kaybolursa M1 doğrulanır. (Tek değişkenli ve daha ucuz bir sürüm: K + `--rrc-olcek 0.255,1.0`, aşağıdaki tur-4 adayı H10. K'deki kalan %19'luk büyütmeyi de kaldırır; kazanç gelirse M1 lehine bir kanıt olur.)
- **M2: Eğitim–değerlendirme keskinlik uyumsuzluğu (F3 + F5).** 256 önbellekte eğitim görüntülerinin çoğu değerlendirme görüntüsünden daha bulanık. Model, değerlendirmede görmediği bir bulanıklık dağılımında eğitiliyor. M1 ile aynı deney ayırır, ek olarak aşağıdaki çapraz değerlendirme de bilgi verir.
- **M3: Değerlendirme yolunun kendisi (F5).** 224×224 girdiler iki önbellekte de neredeyse aynı içerikte ama bit-bit aynı değil (iki aşamalı yeniden örnekleme farkı). Ön-kayıtlı mekanizma (SIRALAMA Tur 3) bunu "ihmal edilebilir" saymıştı.
  **Ayıran deney (eğitimsiz, ≈ 0.1 GPU-saat):** H01 ağırlıklarını 384-önbellek val'inde, K ağırlıklarını 256-önbellek val'inde değerlendirmek. Ağırlıklar yerel `runs/`'ta yok; tur-1/tur-3 Drive senkronunda varsa (`MyDrive/isic34_sync*`) yapılabilir. BAcc değerlendirme önbelleğiyle değişiyorsa M3 payı doğrudan ölçülmüş olur.
- **M4: En-boy yuvarlaması (F6).** 0.1 %'lik squash farkı. Ihmal edilebilir, deney önerilmiyor.
- **M5: Oturum/donanım sürüklenmesi (yapay açıklama).** K tur-3 VM'inde, H01 tur-1 VM'inde koşuldu. Ön-uçuş farkı aynı yönde (+1.8) ve Δ_kaynak 3/3 pozitif. Yine de bu, **tur3b'deki H01 s3,s4 ile sınanmalı** (aynı VM): H01 s3,s4 ortalaması s0–s2 ortalamasından (0.7570) belirgin yüksek çıkarsa Δ_kaynak'ın bir kısmı oturum etkisidir.
- **Doz-yanıt (doygunluk):** `--kisa-kenar 450` ile üretilen önbellekte `hedef_boyut` 600×450 döner ve `_isle`'de `im.size == (W, H)` olduğundan yeniden boyutlandırma yapılmaz. Yani bu önbellek ham JPEG piksellerinin aynısıdır (≈ 8.3 GB disk). K'nin 450-önbellek kolu "kaynak ayrıntısı 384'te doydu mu?" sorusunu cevaplar ve rakip protokolüne (orijinal 600×450) en yakın koldur.

### 2d. Sonuç ve kayıt

- **Etiket E2 "kaynak ayrıntısı etkisi"** ve "K > H05 / 384 girdi bu önbellekte BAcc'ye katkısız" notu. Tur-3 kart kararları (H07, H08) H05'e göre ölçüldüğü için değişmez (SIRALAMA).
- Makale cümlesi taslağı: *"Ablasyon, H05'teki +1.5 puanlık BAcc kazancının 384 px girdiden değil, eğitim kırpmalarının 384 px'lik kaynaktan 224 px'e küçültülmesinden geldiğini gösterdi (kaynak payı +2.3, 3/3 seed; çözünürlük payı −0.8, 1/3). 384 px girdi MEL ve BKL AUC'yi artırdı (+1.7 / +2.1, 3/3), ancak AKIEC/DF sıralamasındaki kayıp nedeniyle dengeli doğruluğa yansımadı."*
- H05 ablasyon (b) 320 px ve (c) çapraz değerlendirme **yeniden önceliklendirilmeli**: (c) M3'ü ayırır ve ucuzdur. (b)'nin bilgi değeri düştü (BAcc katkısı olmayan bir bileşenin doz-yanıtı); yalnız AUC/MEL hikâyesi için anlamlı.

---

## 3. H07 — Cosine lr (ısınmasız, lr_min 1e-6), H05 üstünde

**Ölçüm:** s0/s1/s2 = 0.7669 / 0.7573 / 0.7696, ort **0.7646 ± 0.0064**. Δb **−0.71** (k = 0/3, p = 0.152). Δ5 **−1.03** (p = 0.17; son-5 0.7390 / 0.7493). **Δ5b −3.27** (3/3 negatif). Leaderboard vs baseline +6.85 (vs H05 değil).
İkincil ölçütler: ΔAUC makro −0.26 (k_AUC− 2/3), ΔMEL AUC −1.41 (2/3 negatif), ΔBKL AUC −0.07, ΔDF AUC −0.92; Δ geri-ayar −0.42; ΔLA_ref +1.49 (bilgi); ΔECE **−0.58**; ΔNLL **−1.68**; Δacc −2.44.
Recall: MEL **−4.76 (3/3)**, BKL −4.04 (3/3), NV −2.29, BCC −2.56, AKIEC **+4.76 (3/3)**, DF +3.92. Karışıklık: MEL→NV +2.58, BKL→MEL **+2.02 (3/3)**, DF→NV −1.96 (DF recall 0.706, DF→NV 11.8 %; ebeveyn 0.667 / 13.7 %).

**Kararlılık iddia etiketi (ön-kayıtlı, karar değil): YOK.** En iyi − son5 2.24'ten **2.56**'ya çıktı (≥ 1.0 azalma bekleniyordu). Son-5 seed std'si 0.86, ebeveyn 0.55 (> ebeveyn). Seçilen epoch'lar 9 / 18 / 13; ≥ 16 olan yalnız 1/3 (beklenen ≥ 2/3).

### Neden başarısız (ölçülmüş göstergeler)
1. **Salınım gerçekten söndü, ama söndüğü seviye daha düşük.** `hata-kirilim` dinamik verileri: son-10 epoch BAcc std'si 1.95 → **1.13**, epoch-arası mutlak değişim 2.26 → **1.26** puan. Çizelge kartın beklediği fiziksel etkiyi yaptı. Ancak düşük lr'de (ep 16–20'de lr ≤ 1.5e-5) iterasyon, sabit-lr ebeveynin salınım ortalamasının **altında** bir noktaya yerleşti: son-5 0.7390 / 0.7493, son epoch 0.7376 / 0.7444. Kartın "Δ5 mekanik olarak şişer" varsayımı, söndürülmüş çözümün en az salınım ortalaması kadar iyi olacağını kabul ediyordu. Bu varsayım tutmadı. Ön-kayıtlı beklentinin **tersi** bu yüzden; mekanizma aşağıda ölçüldü, dolayısıyla İNCELE değil.
2. **Olabilirlik iyileşti, BAcc kötüleşti (metrik uyumsuzluğu).** val NLL en iyi değeri 0.5631 → **0.5454**, son epoch 0.6188 → **0.5699**; ECE −0.58; makro AUC'nin en iyi epoch değeri neredeyse aynı (0.9665 / 0.9659). Söndürme LA-kaybını (dolayısıyla NLL'yi) daha iyi optimize etti. Ama argmax operasyon noktası sınıflar arasında kaydı: MEL/BKL/NV recall düştü, AKIEC/DF arttı. BAcc, kaybın optimize ettiği şey değil. Sabit-lr salınımının ürettiği "şanslı tepeler" (seçim iyimserliği ≈ 2.2 puan) gerçek bir BAcc avantajı sağlıyordu.
3. **Eksik uyum değil.** train_loss@20 0.134 / 0.131 (+0.28 puan) ve ep10 0.230 / 0.235. lr integrali yarıya inmesine rağmen eğitim kaybı aynı noktaya geldi. Kartın (ii) riski gerçekleşmedi; (i) riski (Δb ≈ 0 veya altı) gerçekleşti.
4. **Temsil tarafında hafif bedel.** MEL AUC −1.41 (s0 −2.91, s2 −1.98, s1 +0.67) çöküş eşiğinin (−2.5) içinde. MEL recall 3/3 düştü. H05'in MEL kazancının bir kısmını geri alıyor.
- Kart P(TUT) ≈ 0.30 öngörmüştü. Sonuç, kart beklentisinin alt kuyruğunda. Δ5 beklentisinin ihlali yukarıdaki ölçümlerle açıklanabiliyor, arıza alarmı değil.

**Karar: ÖLDÜR.**
**Öğrenilen:** "Cosine lr (20 ep, ısınmasız), 384/LA ebeveyninde epoch-arası salınımı yarıya indirdi (son-10 std 1.95 → 1.13) ve val NLL'yi iyileştirdi (−1.8 puan). Buna rağmen val-BAcc'ı artırmadı (Δb −0.7, 0/3; Δ5 −1.0; seçimsiz kazanç Δ5b −3.3). Söndürülmüş çözüm MEL/BKL recall'unu 3/3 seed'de düşürdü. Bu rejimde seçilen tepe BAcc salınımın yan ürünü değil; sabit lr'nin gezindiği operasyon noktaları gerçekten daha iyi."

---

## 4. H08 — Yalnız-geometrik RandAugment (m9), H05 üstünde

**Ölçüm:** tam koşum **yok**. Ön-uçuş (3 ep, n=2): 0.7086 / 0.6701 → 0.6893. Referans `ebeveyn-h05-onucus` 0.6805.
**Ön-uçuş sağlık bulguları:** plasebo/tek-değişken doğru (5 geometrik işlem + ColorJitter; `RandomResizedCropAndInterpolation(size=(384, 384))`); `yon_vs` +0.88 (eşik −0.06, geçti); `tavan` geçti; OOM yok (tepe 6 179 MB). **Tek ihlal süre kapısı:** `epoch_sure_ort_sn` 267.3 / 176.3 = **1.516 > 1.5**. Kararlı durumda ≈ 1.61×; görüntü hızı 31.7–32.0 img/s, ebeveyn 48.1–48.5 img/s.
**Neden:** Kart bütçesi "≈ 1.0–1.15× ebeveyn" tahminine dayanıyordu ("H05 GPU-bağımlı"). Ama 384² görüntüde PIL afin işlemleri Colab'ın 2 vCPU'sunda veri hattını **CPU-bağımlı** hâle getirdi. Bu, H06'daki (SoG, 1.69×) bütçe tahmin hatasının ikinci örneği: **CPU'da çalışan görüntü-başı işlemlerin maliyeti tahmin edilirken Colab'ın 2 çekirdeği hesaba katılmalı.**
Tahmini tam maliyet: 20 ep × ~244 s ≈ 1.36 sa/seed → 3 seed ≈ **4.1 GPU-saat**. Kart bütçesi 2.35–2.7, tavan (UZAT dahil) 4.6. Kartın öldürme gerekçesi "3 seed > ~3.5 GPU-saat → bütçe dışı" ile tutarlı.

**Karar: ÖLDÜR (bütçe kapısı, ön-kayıtlı).** Etkinlik **ölçülmedi**.
**Ön-uçuş BAcc'si (0.6893 vs 0.6805, n=2, 3 ep) etkinlik kanıtı olarak hiçbir yerde kullanılmamalı.** Tahlil-tur2 §5'teki ön-uçuş sıralama tersinmesi bunun nedeni.

### 4a. Makalede nasıl raporlanır (öneri)
- **Başarısız denemeler tablosunda ayrı bir durum sütunu:** "ÖLDÜR — ön-kayıtlı maliyet kapısı (etkinlik sınanmadı)". "İşe yaramadı" denmez; "sınanmadı" denir.
- Satır metni taslağı: *"Yalnız-geometrik RandAugment (m9; döndürme/kayma/öteleme), 384 px girdide 2 vCPU'lu veri hattını darboğaz yaptı. Ön-uçuş epoch süresi ebeveynin 1.52 katıydı (kararlı durumda ≈ 1.6×). Ön-kayıtlı 1.5× maliyet kapısı nedeniyle tam eğitim yapılmadı; etkinliği bu çalışmada ölçülmedi."*
- Konu başlığının "augmentation" ayağı için dürüst sonuç: renk dahil RandAugment (H04) ve renk sabitliği (H06) ölçüldü ve öldü. **Renk-dışı (geometrik) artırma ise bu bütçede sınanamadı.** Tur 4'te 224 px ebeveyn (K) seçilirse aynı soru, görüntü başına ≈ 0.34× piksel maliyetiyle yeni bir kartla (H08b, yeni gerekçe = maliyet değişti) sınanabilir (§6).
- Sınırlılıklar bölümüne: "Maliyet kapıları CPU'su kısıtlı (2 vCPU) bir ortama göre ayarlandı. Daha güçlü veri hattında geometrik artırma sınanabilir."

---

## 5. Tur 3'ün bilimsel sonucu (makale tablosu için)

| Müdahale (H05 üstüne) | Δb | Δ5 | Δ5b | ΔAUC makro | ΔMEL AUC | Δ geri-ayar | Süre (tam) | Karar |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cosine lr — H07 | −0.71 | −1.03 | −3.27 | −0.26 | −1.41 | −0.42 | 1.01× | ÖLDÜR |
| Yalnız-geometrik RA — H08 | — | — | — | — | — | — | (ön-uçuş 1.52×) | ÖLDÜR (bütçe; sınanmadı) |
| **Ablasyon (a): H01 + 384 önbellek, 224 girdi** | vs H01 **+2.28**; vs H05 +0.81 | vs H01 +1.14; vs H05 −0.09 | — | vs H01 +0.23 | vs H01 +0.25 | vs H01 +5.23 | 0.48× H05 | E2 (karar yok) |

**Ana mesaj:** Tur 3'ün en önemli bulgusu bir kart değil, ablasyon. **Kaynak görüntü ayrıntısı**, yani eğitim kırpmalarının yüksek çözünürlüklü kaynaktan alınması, LA-kayıp üstüne +2.3 puan BAcc ve +5.2 puan önsel-bağımsız BAcc getirdi. Bu, projede ölçülen en büyük tek eğitim-zamanı katkı (H01'in post-hoc LA'yı aşamayan +6.1'i hariç).
Bu bulgu aynı zamanda **K3'teki bir protokol varsayımını çürütüyor**. KURULUM §3 #5, 256 önbelleğin etkisinin "küçük, yönü −" olacağını ve "tüm kollar aynı önbelleği kullandığı için kol karşılaştırmasının etkilenmeyeceğini" yazmıştı. H05 ve K kolları baseline'dan farklı önbellek kullandı (§6b).

---

## 6. Tur 4 önerisi (hipotez-tasarimcisi K4a'ya girdi; karar şef/kullanıcı)

### 6a. Ebeveyn seçimi
- **SIRALAMA Tur 3 kuralı:** "Sonraki ebeveyn = en yüksek Δb'li TUT; **TUT yoksa ebeveyn H05 kalır** (A(a)-E2 ve güç etiketi tahlilcinin tur-4 ebeveyn değerlendirmesine girdi olur)." A(a) E2 maddesi: "K (224 px, ≈ H01 maliyeti) **ucuz ebeveyn adayı** — ebeveyn değişikliği tahlilci/şef kararıdır, **ayrı gerekçeyle**." "K > H05" maddesi: "tahlilci tur-4 ebeveynini yeniden değerlendirir."
  Yani kural varsayılan olarak H05 diyor; K'ye geçiş, tur-2'deki H01 sapmasına benzer **gerekçeli bir sapma**. Bu sapma ön-kayıtta açıkça öngörülmüş.
- **Öneri: tur-4 ebeveyni = K (`h05-abl-a-onbellek384-img224`), gerekçeli sapmayla.** Gerekçeler:
  1. **E2:** H05'in 384-girdi bileşeni BAcc'ye katkısız (en iyi epoch −0.81, 1/3; son-5 +0.09).
  2. **Maliyet:** 0.48× (tam 1 365 s, H05 2 824 s). Kalan bütçede kart sayısı yaklaşık iki katına çıkar.
  3. **Kalibrasyon:** K'nin ECE'si 0.081, H05'inki 0.098. 384 girdinin aşırı güven bedeli yok.
  4. **H08 sorusu yeniden açılabilir:** CPU yükü 224² girdide daha düşük.
- **K'nin zayıf yanları (sapma kaydına yazılmalı):** (i) n=3 ve seed std'si 1.05 (H05'in 2.1×'i). K s3,s4 (≈ 0.75 GPU-saat) **tur 4'ün ilk işi olmalı**; böylece K, H01/H05 s3,s4 ile n=5'te eşleşir. (ii) Seçim iyimserliği 3.13 puan; son-5'te H05 ile eşit. (iii) MEL/BKL AUC'de H05'in gerisinde (−1.73 / −2.11). Makale hikâyesi MEL AUC'yi öne çıkaracaksa bu bir bedel. (iv) Δ_kaynak'ın oturum sürüklenmesinden arınık olduğu tur3b H01 s3,s4 ile doğrulanmalı (§7).
- **Koşullu geri dönüş:** Tur3b sonucunda H01 s3,s4, s0–s2'den belirgin yüksekse (oturum etkisi) veya K s3,s4 sonrası n=5'te K − H05 ≤ −0.5 ise ebeveyn H05'te kalır.

### 6b. Adil kıyas notu (M3) — baseline'a 384 önbellek verilmeli mi?
- **Doğrulandı:** rakip baseline 3/3 koşumda **256 önbellekle** koştu (`runs/20261201-133702/135513/141326_baseline_s*`: `kisa_kenar` 256, `boyut_wh` [341, 256], `img` 224). Rakibin kaynak protokolü (Karabiyik 2026 Tab. 4) orijinal 600×450 görüntüyü kullanıyor (KURULUM §3 #5). Yani 256 önbellek **rakibe karşı bir protokol sapması** ve A(a) bu sapmanın etkisinin küçük olmadığını gösterdi (+2.28, LA ebeveyninde).
- **Sonuç: Evet, verilmeli.** H05 ve K'nin baseline'a göre Δ'sı (+7.56, +8.37) şu an yöntem katkısı ile önbellek katkısını karıştırıyor. "Önerilen yöntem rakibi X puan geçiyor" cümlesi, ancak aynı önbellekle koşulmuş bir baseline'a karşı yazılabilir. Zorunlu adalet kolu: **`baseline-onbellek384`** (baseline komutu aynen + `--onbellek onbellek_384`, 224 px, s0–s2, ≈ 1.1 GPU-saat; K5'teki "≥ 3 seed" için s3,s4 +0.75). Bu kol 384 önbelleğin rakibe katkısını ölçer. LA-kayıp katkısı da aynı önbellekte (K − baseline384) temiz biçimde yeniden ölçülür. **Tur 4'ün başında** koşulmalı (ucuz ve K5 tez cümlesini doğrudan etkiliyor).
  Replikasyon kapısı (YEŞİL, 0.6961) değişmez. 384 önbellek rakibin orijinal-görüntü protokolüne 256'dan **daha yakın**; baseline384 literatür aralığı [0.62, 0.80] içinde kalmalı (aralık dışına çıkarsa beklenti-ihlali teşhisi).
- Tur 1–2'nin 256 önbellekli kolları (H01–H04, H06) kendi aralarında ve baseline'a karşı adil kalıyor (aynı önbellek).

### 6c. Kart adayları (ebeveyn K varsayımıyla; her biri ≈ K maliyeti 0.38 sa/seed → 3 seed + duman + ön-uçuş ≈ 1.4–1.8 GPU-saat)
| Öncelik | Aday | Gerekçe (ölçülmüş) | Not |
|---|---|---|---|
| 1 | **H09 Metadata füzyonu (yaş/cinsiyet/lokasyon, A6)** | En büyük hata kütlesi hâlâ MEL→NV: K'de **20.8 %**, MEL recall 0.639. Tur 1'den beri ertelenen en güçlü aday; ebeveyn belirsizliği artık kalktı. | `--metadata` kancası yok (kod maliyeti). Çıpa 0…+2. Train'de metadata eksikliği denetlenmeli. |
| 2 | **H10 RRC alt ölçeği 0.08 → 0.255** (`--rrc-olcek 0.255,1.0`, mevcut kanca) | §2c M1: A(a) kazancı büyütülmüş-bulanık kırpmaların azalmasıyla tutarlı. K'de kırpmaların ≈ %19'u hâlâ büyütülüyor. Bu kart onları sıfırlar; hem mekanizma testi hem iyileştirme adayı. Ek yan etki: lezyon dışı küçük kırpmalar azalır. | Tek değişken; sıfır kod; maliyet ≈ K. Risk: artırma çeşitliliği azalır, aşırı uyum (val NLL izlenmeli). |
| 3 | **H08b yalnız-geometrik RA, K ebeveyninde** (224 çıktı) | H08 etkinlik ölçülmeden bütçeden öldü. 224² görüntüde afin maliyeti 384²'nin ≈ 0.34×'i. Konu başlığının "augmentation" ayağının renk-dışı sınaması hâlâ açık. | Yeni gerekçe = maliyet koşulu değişti (M9). Ön-uçuş süre kapısı ref `ebeveyn-k-onucus`. H04 (H01/224) ile aynı ölçekte yan yana okunur. |
| (opsiyonel) | K + 450 önbellek (ham piksel; doz-yanıt) | "Kaynak ayrıntısı 384'te doydu mu?" sorusu. Rakip protokolüne en yakın kol. | ≈ 8.3 GB disk; CPU yükü K'den yüksek. Kart veya K5 ablasyonu olarak. |

Kart değil, tur 4'te zorunlu: K s3,s4 (0.75), baseline384 s0–s2 (1.1), M3 çapraz değerlendirmesi (≈ 0.1, ağırlık varsa). **Tur 4'e alınmaması önerilenler:** cosine/EMA çizelge varyantları (H07 öldü; EMA sabit-lr'de ayrı bir soru ama Z3 hedefinin değeri düştü), renk alanı varyantları (H04/H06), 384-girdili kartlar (BAcc katkısı yok; yalnız AUC hikâyesi için K5 ablasyonu).

### 6d. Bütçe ve durma kuralı
- **Harcanan:** ~20.9 GPU-saat (günlük) + tur3b ~2.2 (koşuyor) ≈ 23.1. Tur 3'ün gerçek harcaması ~5.5 (tur3 1.3 + tur3-v2 3.5 + kurulum 0.7); plan 9.6'ydı, H08 tam koşumu yapılmadı.
- **Kalan:** ≈ 37 GPU-saat / 3 tur. K5'e **≥ 8** ayrılır (test yeniden-eğitimleri, baseline384 s3,s4 adalet kolu, H05 ablasyon (b)/(c)). Tur 4–6 için ≈ 29, tur başına ≈ 9.7.
- **Tur-4 tahmini (ebeveyn K):** K s3,s4 0.75 + baseline384 1.1 + `ebeveyn-k-onucus` 0.15 + 3 kart × ~1.6 ≈ **6.8 GPU-saat** (UZAT'la ≤ 8.5).
- **Durma sayacı 1/2.** Tur 4'te ebeveyne göre Δb ≥ +0.5 olan bir TUT yoksa döngü K5'e geçer. Tur 4 belirleyici tur olduğu için kartlar en büyük kalan hata kütlesini hedeflemeli (H09) ve en az birinin P(TUT)'u yüksek olmalı. H10'un kodu yok; mekanizma kanıtı A(a)'dan geliyor.
- K ebeveyniyle eşleştirilmiş Δ std'si muhtemelen ≈ 1.3–1.8 puan (H01 soyu). TUT için +1.0 eşiği n=3'te seed gürültüsüne yakın. Kartlar UZAT bandına düşerse s3,s4 bütçesi (kart başına +0.75) tur payında var.

---

## 7. BEKLEMEDE — Güç uzatması (tur3b: H05 s3,s4 + H01 s3,s4), koşuyor

Sonuçlar gelince bu bölüm doldurulacak. Ön-kayıtlı okuma (SIRALAMA Tur 3, "Güç uzatması"):
- Δb₅ (H05 − H01) ≥ +1.0 **ve** k ≥ 4/5 → "n=5'te tutarlı". +0.5 < Δb₅ < +1.0 → "küçük etki". Δb₅ ≤ +0.5 → "n=5'te doğrulanmadı". Tur-2 TUT kararı değişmez (M9).
- **Bu tahlilin ek kontrolleri (karar değil):**
  (i) **Oturum sürüklenmesi:** H01 s3,s4 (tur-3 VM) ortalamasını H01 s0–s2 (0.7570) ile kıyasla. Fark > +1.0 puan ise Δ_kaynak'ın bir kısmı oturum etkisi olabilir, §6a koşullu geri dönüş devreye girer.
  (ii) K s3,s4 koşulduktan sonra A(a) ayrıştırması n=5'te yeniden raporlanır. E2 etiketi n=3'te verildi ve değişmez (SIRALAMA: n=5'te yeniden uygulama yalnız E3 içindi); n=5 yalnız iddia gücü içindir.
  (iii) H05 vs H01 p (tur-2'de 0.197) n=5'te yeniden hesaplanır.
- Leaderboard n=5'i havuzlar. H07/H08 UZAT'a düşmediği için H05 s3,s4 yalnız güç ve K karşılaştırması içindir.

---

## 8. Bulunan tutarsızlıklar (bilgi; hiçbiri kararı değiştirmiyor)

1. **H08 süre oranı üç farklı biçimde raporlanmış:** kapı dosyası "1.50 > 1.5" (kuyruk duvar-saati 821.0 / 545.9 = 1.504, yuvarlanmış); günlük ve orkestrasyon "1.516" (`epoch_sure_ort_sn`, kartın tanımı ✓); günlük "Öğrenilen" sütunu "epoch ~245 s vs 151 s" (ilk epoch hariç `gecmis.csv`, oran ≈ 1.61). Üçü de eşiği aşıyor. Makalede kartın tanımı (1.516) ve kararlı-durum notu kullanılmalı.
2. **Leaderboard'da A(a) satırı "ablasyon" etiketi taşımıyor** (durum "OK", #1). SIRALAMA Tur 3 Kayıt (1) bu etiketi istiyor. Leaderboard üreticisine etiket eklenmeli veya makale tablosunda A(a) ayrı gösterilmeli. A(a) kart değildi; durma kuralına sayılmadı ✓.
3. **Leaderboard p sütunu baseline'a göre:** H07'nin p = 0.0016'sı vs baseline'dır. Karar p'si vs H05 için 0.152. Ayrıca baseline'a göre Δ'lar, 384 önbellekli kollarda (H05, H07, K) önbellek katkısını içeriyor (§6b).
4. **Kaynak farkı (tur-2 §9.3'ün devamı):** sınıf AUC'leri `tur3-ikincil.csv` (metrics.json) ile `hata-kirilim-*.csv` (val_pred yeniden hesabı) arasında 3.–4. ondalıkta farklı. Örnek: H05 MEL AUC 0.92521 / 0.92573, buna bağlı olarak Δ_çöz MEL +1.73 / +1.78. Ana sayılar tur3-ikincil'den, AKIEC/DF AUC'leri ise (orada yok) hata-kirilim'den alındı.
5. **Günlük, H05 satırı:** süre "2.47×" ön-uçuş oranı; tek tanım 2.44× (tur-2 §9.1'den süregelen not). Günlük, A(a) satırı: "224 girdi H05'in 0.48× süresinde daha yüksek BAcc" doğru, ancak son-5'te eşit olduğu (0.7484 / 0.7493) eklenmeli.
6. **SIRALAMA Tur 3 ön-kayıtlı A(a) mekanizması** ("224 değerlendirmesinde girdiler neredeyse aynı; fark yalnız RRC büyütmesinden, dolaylı etki", Δ_kaynak −0.5…+1.0) ve **KURULUM §3 #5** ("etki küçük, kollar etkilenmez") ölçümle çelişiyor (+2.28). Bu bir arıza değil, beklenti yanlış-kalibre edilmiş. KURULUM §3 #5'e "A(a) ölçümü: +2.28 (LA ebeveyni)" notu ve "H05/K kolları baseline'dan farklı önbellek kullandı" uyarısı eklenmeli (şef/rakip-kurucu; tahlilci değiştirmez).
7. `orkestrasyon_durumu.md` "Sıradaki adım" bölümü hâlâ "K4a tur 3" diyor (bayat). K4a tur 4'e güncellenmeli.

## 9. Orkestratöre devir notları
1. Kart Sonuç bölümleri dolduruldu: H07 ÖLDÜR, H08 ÖLDÜR-bütçe; H05'e "Ablasyon (a) eki (tur 3)" eklendi. Ön-kayıtlı bölümlere dokunulmadı. **M1 mtime kanıtı §1'de kayıtlı** (bu düzenleme mtime'ları değiştirdi).
2. Günlüğe öneri: A(a) satırına son-5 eşitliği ve "kaynak payı p = 0.050" eklenmeli. Başarısız denemeler tablosu için H07 ve H08 "Öğrenilen" cümleleri §3 ve §4a'da.
3. Tur 4 K4a girdisi: §6 (ebeveyn K gerekçeli sapma önerisi + koşullar; baseline384 adalet kolu; H09/H10/H08b adayları; K s3,s4).
4. §7 tur3b bittiğinde doldurulmalı (oturum sürüklenmesi kontrolü ebeveyn kararından önce).
