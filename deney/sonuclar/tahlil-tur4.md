# Tur 4 Tahlili — Konu 3.4 ISIC 2018 T3 (K4c, deney-tahlilci mod 2)

*2026-12-03 · **YEDEK MOD**: ebeveyn `h05-cozunurluk-384` (0.7717 ± 0.0050, n=3; runs `20261202-174254/183059/191806_h05-cozunurluk-384_s{0,1,2}`) · metrik `val_bacc` (max, en iyi val-BAcc epoch'u) · split: iç val (1 504, lezyon-gruplu). Test açılmadı: `test.csv` okunmadı, `test_` anahtarlarına bakılmadı (H09 koşumlarının `metrics.json`'larında `test*` anahtarı: 0/3).*

**Girdiler:** `hipotezler/H09.md` (ön-kayıt), `SIRALAMA.md` "Tur 4" (ebeveyn kapısı, ortak karar protokolü, adalet kolu, durma uyarısı); `sonuclar/tur4-ikincil.csv` (`scripts/tur4_ikincil.py --yedek --varyant h09-metadata-fuzyon-384 --bolum kapi kart adalet guc butce`, bu tahlilde yeniden koşuldu, çıktı aynı); `hata-kirilim-{h09-metadata-fuzyon-384,h05-cozunurluk-384,baseline-onbellek384}.csv`; `tur4-metadata-tek.csv` (+ Colab kopyası `.colab-20261203-164135`); `beklenti-tur4y-asama{1,2,3}.md`, `beklenti-tur4y-r-asama3.md`; `tur4y-birim-kontrol-colab.txt`, `tur4y-r-log-denetim.txt`; `data/data_manifest.md`; `notlar/literatur-cipa.md`; `orkestrasyon_durumu.md`; `gunluk/deney-gunlugu.md`.
Salt-okuma S/D/I denetimi: `runs/*h09-metadata-fuzyon-384_s*/{meta_config.json,metadata_degerlendirme.json,rakip_config.json,config.json,metrics.json}`, `varyantlar/h09-metadata-fuzyon/kos.py`, `scripts/rakip_kos.py` (`LezyonVeriOnbellek`, `split_oku`, `Veri` lambda'sı).
**Ek CPU analizi (bu tahlil, §3 (vii)):** yalnız `data/splits/train.csv` ve `val.csv`'yi okuyan kısa bir betik (kod Ek A'da; yeni eğitim yok, test yok).
**Geçerli tam koşumlar (H09):** `20261203-091024_h09-metadata-fuzyon-384_s0`, `20261203-100713_h09-metadata-fuzyon-384_s1` (kuyruk `tur4y`, makine `2f7f46b4c297`), `20261203-123538_h09-metadata-fuzyon-384_s2` (kurtarma kuyruğu `tur4y-r`, yeni VM `d66acdc8724d`). Özgün s2 `20261203-110404_…_s2` VM kaybıyla yarım kaldı → **geçersiz**, yerele alınmadı, hesaba girmedi.
**Bilgi kolları (kart değil):** B384 `20261203-080234/082524/084813_baseline-onbellek384_s{0,1,2}`; K s3,s4 `20261203-071607/073933_h05-abl-a-onbellek384-img224_s{3,4}`.
**p-değerleri:** eşleştirilmiş t-testi (n=3, df=2, düzeltmesiz). Δb p = 0.027 betikten; diğerleri tahlilcinin `tur4-ikincil.csv` seed-başı Δ satırlarından `scipy.stats.ttest_1samp` ile hesapladığı değerler. Bütün Δ'lar **puan** (×100).

---

## 0. Özet karar tablosu

| Kalem | ort ± std (n=3) | Δb vs H05 (seed) | p | Δ5 (seed) | k | ΔAUC makro / ΔMEL / ΔBKL | Δ geri-ayar | Mekanik kural | **Tahlil kararı (öneri)** |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| **H09-384** metadata füzyonu (yedek mod) | **0.8277 ± 0.0138** (0.8431 / 0.8166 / 0.8234) | **+5.60** (+7.50 / +4.71 / +4.59) | 0.027 | **+5.25** (+6.93 / +6.12 / +2.72) | 3/3 | +0.88 / +1.11 / +0.04 | +5.98 | **İNCELE** (Δb, Δ5 > +4.0; max 0.8431 > 0.84) | **İNCELE-kapandı → "eşik üstü, mekanik açıklamalı"** (TUT etiketi verilmez) |
| Adalet kolu B384 (karar yok) | 0.7116 ± 0.0162 | Δ_ö,rakip (B384 − baseline256) +1.55 (+3.73 / +1.00 / −0.08) | — | — | 2/3 | — | — | R1 | **R1 "önbellek rakibe de yarıyor" doğrulandı** |
| K s3,s4 (güç; karar yok) | K n=5 0.7764 | Δ_kaynak₅ (K − H01) +1.19, k 4/5, p 0.348 | — | — | — | — | — | "n=5'te tutarlı" | etiket doğrulandı (zayıf p notlu) |

**Mekanik kararın doğrulaması (csv ve runs'tan yeniden okundu):**
- **Ebeveyn kapısı:** (a) d_H01 = ort(H01 s3, s4) − 0.7570 = (0.7549 + 0.7969)/2 − 0.7570 = **+1.89 > +1.0 → TETİKLENDİ → yedek ebeveyn H05** ✓. (b) n=5 ort(K − H05) = −0.48 > −0.5 → geçti (bilgi; (a) yüzünden yedek mod sürüyor) ✓. Bilgi: d_H05 = +2.40 (aynı yön).
- **H09-384:** Δb +0.0560 > 0.040 ✓ ve Δ5 +0.0525 > 0.040 ✓ ve max val_bacc 0.8431 > 0.84 ✓ → **İNCELE** (üç bağımsız tetik). Diğer İNCELE ayakları tetiklenmedi: ΔAUC makro +0.88 < +2.0; metadata-tek val BAcc 0.332 < 0.60. ÖLDÜR ayağı yok (Δb > +0.5, Δ5 > 0; AUC çöküşü yok: ΔAUC > 0 ve k_AUC− = 0, ΔMEL +1.11 > −2.5; ön-uçuş epoch oranı 192.0 / 175.6 = **1.093 ≤ 1.5**). GEÇERSİZ ayağı yok (bkz. §2 (i), (ii); `param_sayisi` 4 089 987 > 4 016 515). TUT'un sayısal ayakları sağlanıyor (Δb ≥ +1.0, Δ5 ≥ +1.0, k ≥ 2), ama İNCELE olduğu için **TUT verilmez** (ön-kayıt).
- Görevde verilen sayılar (s0/s1/s2 0.8431 / 0.8166 / 0.8234; Δb +0.0560; Δ5 +0.0525; k 3/3; p 0.027; B384 0.7116; K − H05 n=5 −0.0048; d_H01 +0.0189) csv ve runs ile birebir tutarlı.

**Kırmızı bayrak sayısı: 1** (H09: görülmemiş-kadar-iyi eşiği aşıldı → İNCELE; §2'de kontrol listesi temiz çıktı, bayrak kapandı). Plasebo bulgusu yok; n=3; beklentinin tersi yok (beklentinin **üstü** var).
Sarı/ödünleşim notu: **6** (§1 seed std; §2 (iv) maskeli beklenti dışı; §3 DF yoğunlaşması; §3 BKL bedeli; §4 oturum hassasiyeti; §6 kısayol yorum sınırı).

---

## 1. Ortak S/D/I denetimi

| Kontrol | Bulgu | Durum |
|---|---|---|
| Ön-kayıt (M1) | `H09.md` mtime 2026-12-03 07:31:08 (+03) = 04:31 UTC. İlk `h09-*` koşumu (`20261203-063241_h09-metadata-fuzyon-384-duman_s0`) `baslangic` 06:32:49 (Colab, UTC). Yerel dumanlar 07:55 / 08:09 (+03). Hepsi mtime'dan sonra. **Bu tahlil Sonuç bölümünü doldurduğu için mtime değişecek; kanıt burada kayıtlı.** | OK |
| Split | 3/3 koşumda `rakip_config.json → onbellek_meta.split_sha256` train `0d5c2a689617…`, val `686b131ab85f…`, resmi_val `74b384aeef5c…`; H05 s0, K s0, B384 s0 ile aynı; yerel `sha256sum data/splits/{train,val}.csv` aynı değeri veriyor | OK |
| Tek değişken | `rakip_config.json` H09 ↔ H05 s0 karşılaştırması (yol/seed/zaman alanları hariç): **tek fark `param_sayisi`** (4 016 515 → 4 089 987; s2'de ek olarak `cudnn` 92800 → 92801, yeni VM). `egitim_donusumu` / `degerlendirme_donusumu`, kayıp `la_tau1`, `img` 384, önbellek 384, optim, lr, epoch aynı | OK |
| Değişikliğin devreye girmesi | `param_sayisi` farkı +73 472 = dal 71 680 + baş farkı 1 792 (birim kontrol K1g analitik eşit); `meta_config.json → ilk_egitim_batch.metadata_sifirdan_farkli_satir_orani` 1.0; maske oranları train ≈ 0.10/grup, val 0 (K1e) | OK |
| Beklenti kapıları | aşama 1–2 GEÇTİ; aşama 3 `tur4y` ve `tur4y-r` "GEÇTİ (uyarılı)": `aralik` [0.62, 0.84] **ortalama** üzerinden geçti (0.8299 n=2; 0.8234 n=1). `tavan` ve `sure_orani` kuralları kuyruk-dışı referans (H05) yüzünden "veri yok" uyarısı verdi → ikincil betikte denetlendi (tavan aşıldı → İNCELE). | not |
| Seed varyansı | std H09 1.38 / H05 0.50 = **2.76×** (> 2× → rapor). Kaynağı büyük ölçüde DF (s0 17/17, s1–s2 16/17) ve s2'nin erken seçilen epoch'u (8; s0, s1: 17) | SARI |
| Süre (tek tanım: tam eğitim oranı) | 3 351 s / 2 824 s = **1.19×** (kart ≤ 1.5); ön-uçuş epoch 1.093. Kart yedek-mod tahmini ≈ 0.80 sa/koşum; ölçülen 0.93 sa | OK (tahmin biraz düşük) |
| Test kilidi | `metrics.json` 3/3'te `test*` anahtarı yok; `tur4y-r` log denetimi `test_ 0`; `rakip_kos.split_oku` adında "test" geçen dosyayı reddediyor | OK |

---

## 2. H09-384 — İNCELE kontrol listesi (kartın "Literatürde görülmemiş kadar iyi eşiği" satırı)

| # | Madde | Kanıt (dosya → değer) | Sonuç |
|---|---|---|---|
| (i) | Öznitelik listesinde yalnız yaş/cinsiyet/konum türevleri; yasak sütun yok | `runs/{091024,100713,123538}_…/meta_config.json`: `oznitelikler` 3/3 aynı 18 öğe = `yas_z, yas_eksik, sex_male, sex_female, loc_{abdomen, acral, back, chest, ear, face, foot, genital, hand, lower extremity, neck, scalp, trunk, upper extremity}`; `okunan_sutunlar` = `["age","sex","localization"]`. `dataset`, `dx_type`, `diagnosis_confirm_type`, `lesion_id`, `grup_id`, `label*`, `image_id` içeren öznitelik **0**. Kod: `kos.py` satır 60 `META_SUTUNLAR = ("age","sex","localization")`; `kodla()` (satır 127–141) yalnız bu üç sütunu okur. `image_id` / `label_idx` yalnız `rakip_kos.LezyonVeriOnbellek` tarafından önbellek satırı ve hedef için okunur (metadata vektörüne girmez). Birim kontrol K1b (dinamik erişim kaydı: `['age','localization','sex']`) | **TEMİZ** |
| (ii) | Val metadata'sı val.csv'den `image_id` ile eşleşiyor; val yaş-eksik ≤ %2 | **Kod okundu:** `rakip_kos.main` val kümesini `Veri(va, tf_deger)` ile kurar (`rakip_kos.py` 456/465); `va` = `split_oku(splits, "val")` → `val.csv` satırları. `MetaVeriOnbellek.__init__` aynı `satirlar` listesinden `self.meta = [kd.kodla(r) for r in satirlar]` üretir; `__getitem__(i)` görüntüyü `satir_no[i]` = `idx[satirlar[i]["image_id"]]`'den, metadata'yı `self.meta[i]`'den alır → **aynı satır, aynı image_id**; train satırlarından val'e değer taşınmaz. `meta_config.json`: `val_kaynagi` "data/splits/val.csv (image_id ile ayni satir)", `val_yas_eksik_orani` **0.0113** (17/1 504) ≤ 0.02. Tahlilcinin bağımsız sayımı (`val.csv`, boş/nan): 17 ✓. Birim kontrol K1c: 20 örnek val.csv satırıyla eşit, train∩val image_id 0 | **TEMİZ** (not: kartın "9/1 504" sayısı manifestten; §7-1) |
| (iii) | Sözlük ve yaş ort./std yalnız train.csv'den | `meta_config.json` 3/3: `kaynak_sozluk` "data/splits/train.csv", `yas_ort_train` 51.9573, `yas_std_train` 17.0343, `n_train` 8 511, `n_train_yas_eksik` 40. Kod: `MetaKodlayici(tr)` yalnız `split_oku(..., "train")` satırlarıyla kurulur (satır 386–387). Tahlilcinin train.csv'den bağımsız hesabı: μ 51.957, σ 17.034, konum sözlüğü aynı 14 kategori ✓ | **TEMİZ** |
| (iv) | Maskeli değerlendirme | `metadata_degerlendirme.json` (en iyi ckpt yeniden değerlendirmesi `yeniden_fark` 0.0, 3/3): **tüm-maskeli** 0.8143 / 0.7775 / 0.7710 → **0.7876**; **yaş-maskeli** 0.8370 / 0.8039 / 0.8013. Metadata'nın çıkarımdaki katkısı (tam − tüm-maskeli) **+4.01** (+2.88 / +3.91 / +5.23; p = 0.028). Tüm-maskeli − H05 = **+1.59** (+4.61 / +0.80 / −0.64; p = 0.42; kart beklentisi −4.0 … 0.0 → **üstünde**). Yaş-maskeli − H09 = **−1.36** (−0.62 / −1.27 / −2.21; kart −2.0 … 0.0 → içinde). Makro AUC tüm-maskeli 0.9694 / 0.9687 / 0.9660 (H05 0.9652 / 0.9607 / 0.9673). MEL recall tüm-maskeli 0.716 (H09 tam 0.738, H05 0.669). | **TEMİZ**; "modalite tembelliği" etiketi **yok** (eşik < H05 − 3.0) |
| (v) | Metadata-tek val BAcc < 0.60 | `sonuclar/tur4-metadata-tek.csv` **0.3322** (yerel); Colab kopyası **0.3298** (fark 0.24 puan; aynı öznitelikler ve model tanımı, sklearn sürüm farkı olası; ikisi de kart sağlık aralığı 0.30–0.50 içinde, 0.60'ın çok altında). Makro AUC 0.776. Tahlilcinin bağımsız yeniden hesabı (Ek A, aynı kodlama, yerel sklearn): 0.3322 ✓ | **TEMİZ** |
| (vi) | Split sha256 K/H05 ile aynı | §1 Split satırı (train `0d5c2a689617…`, val `686b131ab85f…`, 3/3 + H05 + K + B384) | **TEMİZ** |
| (vii) | Ek sızıntı/kısayol kuşkuları (eksiklik örüntüsü ↔ kaynak; kaynak ↔ sınıf) | §3'te ayrıntı. Özet: eksiklik ('unknown' konum, eksik yaş/cinsiyet) **vidir_modern** ve **NV**'de yoğun, ama val'de 36/1 504 görüntü (%2.4) ve bu alt gruplarda H09 **kazanç göstermiyor**. Metadata kaynağı (dataset) yalnız kısmen kodluyor (val BAcc 0.456; şans 0.25). Dataset, metadata'nın taşımadığı sınıf bilgisini taşıyor (+10.1 puan BAcc). Lezyon-gruplu split: train∩val lezyon 0, grup 0 (`data_manifest.md` (b)) | **Sızıntı yok; yorum sınırı var** (makalede "kısayol" paragrafı) |
| (viii) | Kazancın kaynağı | §3: Δb'nin **+4.20 puanı (%75) DF'den** (n=17; recall 0.667 → 0.961, +5 görüntü/seed). DF dışı altı sınıfın katkısı **+1.40** (3/3, p = 0.006), kartın beklenti aralığının (+0.5 … +2.5) içinde ve Gessert 2020 B0 satırlarıyla (+1.6 … +2.1) uyumlu. DF'nin metadata imzası güçlü (train'de DF'nin %71'i alt ekstremitede, diğer sınıflarda %20) | **Mekanik açıklama var** |

### 2a. Mutlak 0.84 tavanı (s0 = 0.8431) — açık tartışma
- **Ne oldu:** kuyruğun `aralik` kuralı [0.62, 0.84] **ortalamaya** uygulanır ve 0.8277 ile geçti. Kartın İNCELE ayağı "mutlak val_bacc > 0.84" ise ortalama mı seed mi diye belirtmiyor. İkincil betik tutucu okumayı uyguladı (**herhangi bir seed**, max 0.8431). Tahlil bu okumayı **benimsiyor**: tavan yorumla gevşetilmez. İNCELE tetiklendi.
- **Tavanın anlamı:** çıpa §3.3 KIRMIZI üst sınırı (0.84), **düz-CE baseline** için "lezyon sızıntısı veya istemeden dengeleme şüphesi" diye konmuştu (`literatur-cipa.md` §3.3; §4 sonu: "Baseline mutlak tavan: 0.84"). H09 düz-CE değil: LA-kayıp (bilerek dengeleme) + 384 önbellek + metadata. Literatürde lezyon-gruplu HAM10000 CV'de güçlü tariflerle 0.84'ün üstü raporlanmış: Shen ve ark. 2022 Tab. 1, EfficientNet-B0…B7 0.845–0.883 (çıpa B4). Yani 0.84 bu model için "görülmemiş" değil. **Ama bu bir gerekçe, gevşetme değil:** tavan aşımı İNCELE'yi tetikledi ve kapanması aşağıdaki iki ölçüme dayanıyor.
- **Sızıntı adayları dışlandı:** (1) lezyon sızıntısı: train∩val lezyon 0, grup 0, SHA256 ortak 0 (`data_manifest.md` (b)); split sha256 aynı. (2) Sütun sızıntısı: (i)–(iii), (v) temiz. (3) Metrik/değerlendirme: `metadata_degerlendirme.json → val_bacc_yeniden` = `metrics.json → val_bacc` (fark 0.0, 3/3).
- **Aşımın kaynağı ölçüldü:** s0 DF recall **17/17 = 1.000** (H05 s0 0.588). s0'da DF recall H05 düzeyinde kalsaydı BAcc 0.8431 − (1.000 − 0.588)/7 = **0.7843** olurdu. Yani 0.84 aşımı tek bir küçük sınıfın (n=17) tamamen doğru sınıflanmasından geliyor. Sızıntı imzası değil.

### 2b. Oturum/ebeveyn hassasiyeti (kapı (a)'nın gölgesi)
Kapı (a) H01/H05 s3,s4'te +1.9 / +2.4 puanlık yükselme gösterdi. H09 s0,s1 aynı makine damgasında (`2f7f46b4c297`), eşleştirilmiş H05 s0–s2 ise tur-2'de koşuldu. En kötü durum varsayımları:
- H09 ort − ort(H05 s3,s4) (aynı damga, en geç ve en yüksek H05 seed'leri; 0.7957): **+3.20**.
- H09 ort − ort(H05 n=5) (0.7813): **+4.64**.
- H09 s2 **başka bir VM'de** (`d66acdc8724d`) koşuldu ve kendi eşi H05 s2'ye göre **+4.59** verdi → kazanç makine değişikliğiyle kaybolmuyor.
- K s3,s4 (aynı damga, tur-4) ortalaması 0.7715, K s0–s2'nin (0.7798) **altında**. Yani "aynı VM'de geç koşulan her şey yükselir" diye bir örüntü yok; d_H01 / d_H05 büyük ölçüde s4 kaynaklı (H01 s4 0.7969, H05 s4 0.8105, ama K s4 0.7655) ve seed etkisiyle ayrıştırılamıyor.
**Sonuç:** Δb'nin büyüklüğü (+3.2 … +5.6) oturum varsayımına duyarlı; **yönü ve DF-dışı katkısı (+1.40, 3/3) duyarlı değil**.

---

## 3. Kazancın kaynağı ve kısayol denetimi (madde vii–viii ayrıntısı)

### 3a. Sınıf bazlı ayrıştırma (`hata-kirilim-h09-metadata-fuzyon-384.csv` − `hata-kirilim-h05-cozunurluk-384.csv`; B384 bilgi)

| Sınıf (val n) | Recall H09 / H05 / B384 | Δ recall | BAcc'ye katkı (Δ/7) | AUC H09 / H05 | Δ AUC |
|---|---|---:|---:|---|---:|
| DF (17) | **0.961** / 0.667 / 0.510 | **+29.41** (+41.2 / +23.5 / +23.5) | **+4.20** | 0.995 / 0.962 | **+3.24** |
| MEL (168) | 0.738 / 0.669 / 0.591 | **+6.94** (+1.8 / +12.5 / +6.5) | +0.99 | 0.936 / 0.926 | +1.11 |
| AKIEC (49) | 0.789 / 0.741 / 0.687 | +4.76 | +0.68 | 0.984 / 0.971 | +1.33 |
| BCC (78) | 0.752 / 0.726 / 0.752 | +2.56 | +0.37 | 0.977 / 0.977 | +0.03 |
| NV (1 006) | 0.860 / 0.863 / 0.928 | −0.27 | −0.04 | 0.962 / 0.957 | +0.49 |
| BKL (165) | 0.725 / 0.752 / 0.624 | **−2.63** | −0.38 | 0.961 / 0.960 | +0.04 |
| VASC (21) | 0.968 / 0.984 / 0.889 | −1.59 | −0.23 | 0.998 / 0.999 | −0.10 |
| **Toplam** | | Σ = +39.18 | **+5.60** ✓ (= Δb) | makro 0.9732 / 0.9644 | +0.88 |

- **DF hariç katkı: +1.40** (seed: +1.62 / +1.35 / +1.23; 3/3; p = 0.006). Kart beklentisi (+0.5 … +2.5, merkez +1.3) ve Gessert 2020 Tab. 1 EN-B0 satırları (+1.6 / +1.9 / +2.1) ile uyumlu.
- **DF mekanizması:** DF→NV **13.7 % → 0.0 %** (3/3), DF tahmin sayısı 43.0 → 48.3 / seed (yalnız %12 artış), DF precision 0.276 → 0.343. Yani model DF'yi fazla tahmin ederek değil, **daha iyi ayırarak** kazanıyor (DF AUC +3.24, 3/3). Metadata imzası (Ek A (5)): train DF'lerinin **70/98'i (%71) alt ekstremitede** (DF dışı %20.3); val DF'lerinin 12/17'si alt ekstremite, 2/17'si ayak. Metadata-tek LR DF recall'u **0.882**, ama precision'ı 0.037 (407 DF tahmini): konum tek başına zayıf ama görüntüyle birleşince güçlü bir koşullu önsel. Bu klinik olarak bilinen bir örüntü; bu çalışmada kaynak olarak yalnız yerel veri sayımı kullanılıyor (yeni atıf eklenmedi).
- **H05'in DF zaafı:** tur-3 E2 ayrıştırmasında 384 girdi DF recall'unu −7.84 puan düşürmüştü (tahlil-tur3 §2a). Yedek-mod ebeveyni (H05, DF recall 0.667) bu yüzden DF'de K'den (0.745) zayıf. Δb'nin bir kısmı **H05'in kendi zaafının telafisi**. K ebeveyninde DF payı muhtemelen daha küçük çıkar (ölçülmedi; §5 öneri 2).
- **MEL (kartın hedef hücresi):** recall +6.94 (kart +2 … +8 → **içinde**), AUC +1.11 (kart +0.5 … +2.5 → içinde). MEL→NV yalnız −1.19 puan (15.3 % → 14.1 %; kart −2 … −6 → **altında**). MEL kazancı NV'den değil, BKL/DF/VASC'tan gelen kaçışların azalmasından: MEL→BKL 14.0 → 8.3, MEL→DF 8.0 → 6.3 (sayı/seed).
- **Yaş mekanizması kartın öngördüğü bantta değil:** MEL recall 30–44 yaşta **−5.6** (n=24), 45–59'da +4.9, 60–74'te **+11.0**, 75+'da **+12.5**. Kart "30–59 bandında MEL kaçırma" hedeflemişti; ölçülen kazanç yaşlı hastalarda. Yaş, "yaşlı → MEL" yönünde bir önsel gibi çalışıyor. **Bedeli:** BKL recall −2.63, **BKL→MEL +3.43 puan** (7.7 % → 11.1 %; BKL de yaşlı hasta sınıfı).
- **Kalibrasyon iyileşti:** ECE 0.0983 → 0.0713 (−2.70), NLL 0.652 → 0.563. Geri-ayar BAcc +5.98 (3/3) → "temsil kazancı" etiketi **doğrulandı** (ΔAUC > 0, 3/3, ve Δ geri-ayar ≥ +1.0).

### 3b. Kısayol denetimi — metadata kaynağı (dataset) dolaylı kodluyor mu? (Ek A; yalnız train/val)

| Ölçüm | Değer | Okuma |
|---|---|---|
| Eksiklik örüntüsü × kaynak (train) | yaş-eksik 40: vidir_modern **38**, molemax 2. Cinsiyet-unknown 39: vidir_modern **39**. Konum-unknown 198: vidir_modern **171**, rosendahl 13, molemax 10, vienna 4. Val: yaş-eksik 17 (vidir_modern 15), cinsiyet-unknown 18/18 vidir_modern, konum-unknown 36/36 vidir_modern | Eksiklik ≈ **vidir_modern imzası** |
| Eksiklik örüntüsü × sınıf (train) | konum-unknown 198'in **165'i NV** (%83; genel NV oranı %67); yaş-eksik 40'ın 32'si NV | Eksiklik zayıf bir "NV" ipucu |
| Yalnız 3 eksiklik bayrağı → dataset (LR, train→val) | BAcc **0.268** (şans 0.25), acc 0.426 | Eksiklik tek başına kaynağı neredeyse kodlamıyor (nadir) |
| 18 öznitelik → dataset (LR, dengeli) | val BAcc **0.456**, acc 0.462 (çoğunluk acc 0.400) | Metadata kaynağı **kısmen** kodluyor (yaş/konum dağılımları kaynağa göre farklı) |
| Yalnız dataset → sınıf (LR) | val BAcc **0.303** | Kaynak sınıfla ilişkili (molemax %94 NV, rosendahl %13 AKIEC) |
| Metadata → sınıf / metadata + dataset → sınıf | **0.332 / 0.433** (+10.1) | Kaynağın sınıf bilgisinin büyük kısmı metadata'da **yok** |
| Karşılıklı bilgi (train, plug-in, bit) | H(Y) 1.632; I(Y;D) 0.277; I(Y;M) 0.551; I(D;M) 0.530 (M: 402 hücreli birleşik değişken → yukarı yanlı) | Bilgi |
| Eksiklik alt gruplarında H09 (hata-kirilim) | konum-unknown (n=36): acc 0.907 vs H05 0.917; yaş-eksik (n=17): 0.922 vs 0.961; cinsiyet-unknown (n=18): 0.796 vs 0.815 | **Kazanç eksiklik alt gruplarından gelmiyor** (hepsinde H05 ≥ H09) |
| Eğitim maskesi (yapısal) | 'unknown' konum = tüm-sıfır; eğitimde her grup p=0.1 ile tüm-sıfıra maskeleniyor → tüm-sıfır konum vektörlerinin ≈ %80'i rastgele maskeden (≈ 831 / epoch), ≈ %20'si gerçek 'unknown'dan (198) geliyor | 'unknown → NV' kısayolu eğitimde seyreltiliyor |
| Yaş = 0 kodu | train'de 39 satır `age=0.0` (hepsi vidir_modern; NV 30, BKL 5, VASC 4), z = −3.05 olarak kodlanıyor (eksik değil). Val'de 0 satır | Val sonucunu etkilemez; **K5 test riski** (test.csv okunmadı; §5) |

**Yorum (makale için):** Sızıntı yok: hiçbir kaynak/edinim/etiket sütunu modele girmiyor ve eksiklik alt gruplarında kazanç yok. **Yorum sınırı:** yaş/konum dağılımları kaynağa göre farklı olduğundan metadata kaynağı kısmen kodluyor (BAcc 0.456). Kaynak da sınıf dağılımıyla ilişkili. Bu yüzden metadata kazancının bir kısmı "hastaya özgü klinik bilgi" yerine "veri toplama merkezinin sınıf karışımı" olabilir. Bu pay bu verilerle ayrıştırılamaz. Test'te train'de olmayan bir kaynak var (kart başlığı, manifest), dolayısıyla bu pay test'e taşınmayabilir. Kazancın %75'inin klinik olarak anlamlı tek bir imzadan (DF ↔ alt ekstremite) gelmesi "merkez kısayolu" açıklamasını zayıflatıyor ama dışlamıyor.

---

## 4. Karar önerisi — H09-384

**Öneri: İNCELE-kapandı → "eşik üstü, mekanik açıklamalı".** TUT etiketi **verilmez** (ön-kayıt; tavan gevşetilmez). GEÇERSİZ değil, İNCELE-açık da değil.

Gerekçe (H01 emsali: `SIRALAMA.md` tur-2 başı "H01 — İNCELE → teşhis kapandı ('eşik üstü, mekanik açıklamalı'; kontrol listesi temiz) … TUT etiketi verilmedi, tavan gevşetilmedi. Tur-2 ebeveyni"):
1. Kartın İNCELE kontrol listesinin yedi maddesi (i)–(vi) **temiz** (§2); GEÇERSİZ koşullarının hiçbiri yok (yasak sütun 0; `param_sayisi` > K; val yaş-eksik %1.13 ≤ %2).
2. Aşımın **mekanizması ölçüldü**: +5.60'ın +4.20'si DF (n=17; 5 görüntü/seed), metadata imzası güçlü ve klinik olarak anlamlı; DF dışı katkı +1.40 (3/3, p = 0.006) literatür aralığında. Mutlak 0.84 aşımı (s0) tamamen DF 17/17'den.
3. Sızıntı imzası yok: maskeli değerlendirmede görüntü dalı çökmüyor (tüm-maskeli 0.7876 ≥ H05), metadata-tek 0.332, eksiklik alt gruplarında kazanç yok.

**İNCELE-açık için en güçlü argüman (kayda):** DF açıklaması model düzeyinde **doğrudan** değil, kırılım + veri sayımıyla ölçüldü (konum-maskeli değerlendirme yapılmadı; ağırlıklar yerelde yok, Drive senkronunda). Bu açık bir mekanizma doğrulamasıdır, sızıntı kuşkusu değildir → K5 ablasyon listesine alınmalı (§5), İNCELE'yi açık tutmayı gerektirmiyor.

**Ödünleşim/iddia notları (M7):** BKL recall −2.63, BKL→MEL +3.43; VASC −1.59 (21'de 1 görüntü/3 seed); seed std 2.76× ebeveyn; s2'nin en iyi epoch'u 8 (en iyi − son-5 4.06); maliyet 1.19× (3 351 s/koşum; H05 soyunda en pahalı kol). `val_bacc_resmi_val` (193, metadata yok → tüm-eksik kodlama, yalnız rapor): H09 0.8680, H05 0.8474.

**Öğrenilen (başarısız denemeler/sınırlılıklar tablosu için):** "Hasta metadata'sının (yaş, cinsiyet, konum; Gessert 2020 dalı, ortak 20-epoch eğitim) eklenmesi, LA-kayıp + 384 px ebeveynde iç-val BAcc'ı +5.6 puan artırdı (0.772 → 0.828, 3/3, p = 0.027). Ön-kayıtlı +4 puan tavanını aştığı için sızıntı denetimine alındı. Denetim temiz çıktı. Kazancın %75'i 17 görüntülük DF sınıfından geldi (recall 0.67 → 0.96; DF'lerin %71'i alt ekstremitede). Diğer altı sınıftaki katkı +1.4 puan, literatürle uyumlu. Metadata çıkarımda +4.0 puan katkı yaptı (tam − tüm-maskeli); görüntü dalı tek başına ebeveynin altına düşmedi."

---

## 5. Sonraki adım önerisi (karar şefin)

### 5a. Durma sayacı
- **Lafzi okuma (SIRALAMA Tur 4 "Durma kuralı"):** "tur-4 Δ = en iyi TUT kartın Δb'si … **TUT yoksa** … sayaç 2/2 → K5." H09 TUT almadığı için lafzen **2/2 → K5**.
- **K1 tanımı** (`orkestrasyon_durumu.md` K1: "durma: ardışık 2 tur ΔBAcc < 0.5 puan"): tur-4'ün ölçülmüş ilerlemesi Δb +5.60 (en kötü oturum varsayımında +3.20; DF hariç +1.40). Üçü de ≥ +0.5 → **durma tetiklenmez, sayaç 0/2.**
- **Emsal:** H01 İNCELE-kapandı kartı "ilerleme" olarak kullanıldı (tur-2 ebeveyni). Tur 1'de başka TUT'lar olduğu için sayaç sorusu orada doğmadı → **doğrudan emsal yok**.
- **Tahlilci önerisi:** SIRALAMA'nın "TUT" şartı, sızıntılı ya da açıklanamayan bir sıçramanın ilerleme sayılmasını engellemek için var. İNCELE kapandığı ve ölçülmüş ilerleme K1 eşiğinin çok üstünde olduğu için **sayaç 0/2 (sıfırlanır)** önerilir. Gerekçeli sapma olarak kaydedilmeli: "İNCELE-kapandı kart durma sayacı için ilerleme sayıldı; TUT etiketi verilmedi". Lafzi okumayı tercih eden şef için alternatif: **K5'e geç** ve §5b'deki 1–3. kalemleri K5 ablasyonu olarak koş. Bilimsel içerik iki yolda da aynı; fark yalnız yeni kart (H11+) açılıp açılmayacağı.

### 5b. Tur 5 seçenekleri (sayaç sıfırlanırsa) veya K5 ablasyonları (lafzi yol)
Bütçe: harcanan ≈ 30.3 / 60 GPU-saat (günlük), kalan ≈ **29.7**, K5'e ≥ 8 ayrılmış → tur 5(–6) için ≈ **21.7**. Tur-4 kümülatif C = 5.45 (betik; kuyruk günlüğü).

| Öncelik | Kalem | Neden | Maliyet (GPU-saat; kaynak) |
|---|---|---|---|
| 1 (zorunlu, her iki yolda) | **Metadata'lı adalet kolu**: `baseline-onbellek384` + aynı metadata dalı (düz CE, 224, s0–s2) — H09 Ablasyon (a) | "Rakibi geçer" cümlesinin **tek adil** birincil karşılaştırması bu. H09-384 − B384 = **+11.61** (+11.29 / +11.52 / +12.02) yalnız "çok-modlu; rakip görüntü-tek" etiketiyle **ikincil** satır olabilir. H09-384 − baseline256 = +13.16 ise önbellek + metadata + 384 girdi + LA'yı karıştırır, birincil olamaz | ≈ 1.1 (H09 kartı) |
| 2 | **H09 ana mod (ebeveyn K, 224 px)** — kartta ön-kayıtlı (`h09-metadata-fuzyon`, ref `ebeveyn-k-onucus`; varyant ve birim kontroller hazır) | (i) Yedek mod ebeveyninin DF zaafı Δb'yi şişiriyor (§3a). K'de (DF recall 0.745) gerçek metadata payı ölçülür. (ii) Kapı (a)'nın oturum kuşkusu zayıfladı (§2b: K s3,s4 yükselmedi; makine damgası aynı — §7-5). (iii) Maliyet 0.40 sa/koşum, 384'ün 0.43×'i → K5 test yeniden-eğitimleri ucuzlar. Tur-5 ebeveyni bu sonuca göre seçilir | ≈ 1.4 + `ebeveyn-k-onucus` 0.16 |
| 3 | **Konum/yaş/cinsiyet-maskeli değerlendirme** (eğitimsiz; Drive'daki H09-384 ckpt'leriyle; `maskeli_degerlendirme`'ye "konum" modu eklenir — yeni kod, deney-yurutucu) | DF mekanizmasının model düzeyinde doğrulanması: konum maskelenince DF recall'u H05 düzeyine dönmeli. Kart Ablasyon (b)'nin eğitimsiz, ucuz karşılığı | ≈ 0.1 |
| 4 | H09-384 s3,s4 (H05 s3,s4 ile eşleşik, n=5) | Seed std 2.76×; §2b oturum hassasiyetini doğrudan ölçer (aynı damgadaki H05 s3,s4'e karşı) | ≈ 1.9 (ölçülen 0.93 sa/koşum) |
| 5 | B384 s3,s4 | K5 n=5 hedefi; betik kapısı C + 0.71 = 6.16 ≤ 8.0 | 0.71 |
| 6 (koşullu) | **H10 / H08b (askıda, ölü değil)** | İkisi de K ebeveyni için ön-kayıtlı. Tur-5 ebeveyni K kalırsa (öneri 2 sonucuna göre) ön-kayıtlarıyla koşulabilir. Ebeveyn H09 olursa yeni kart gerekir (H10b; 0.255 eşiği 224 px çıktıya özgü). H10 P(TUT) ≈ 0.30, H08b ≈ 0.25 (SIRALAMA); metadata kazancının yanında bilgi değerleri düşük. Önerim: **H10 yalnız öneri 2 TUT alırsa** birleşim hazırlığı olarak; H08b'yi bırak (başarısız-deneme tablosunda "sınanmadı" kalır) | 1.4 / 2.0 |

Önerilen tur-5 paketi: 1 + 2 + 3 (+ 4) ≈ **2.8 (+1.9) GPU-saat**. K5 payını rahatça korur.

### 5c. K5 için şimdiden notlar
- **Test eksiklik kayması:** test'te yaş eksikliği ≈ %18.7 (manifest; test.csv okunmadı), val'de %1.1. Yaş-maskeli val −1.36 puan. Doğrusal kaba tahminle test'te ≈ −0.25 puan beklenir (hipotez, ölçülmedi). Ayrıca test'te train'de olmayan bir kaynak var (Gessert 2020'nin resmî testte −0.2'si ile aynı risk). Kartın Ablasyon (d) maddesi zorunlu: **metadata'lı ve tüm-maskeli iki test satırı + yaş-eksik alt grup ayrı.**
- Test'teki `age=0` kodlaması (train'de 39 satır, hepsi vidir_modern) K5 öncesi kontrol edilmeli: eksik mi gerçek mi? Bu kontrol yalnız sayım olarak, K5 kilidi açıldıktan sonra yapılır.
- Makale iddia hiyerarşisi: (1) görüntü-tek katkılar (önbellek R1, LA@384 +6.82, K/H05) B384'e karşı; (2) metadata katkısı yalnız metadata'lı adalet koluna karşı; (3) resmî ISIC 2018 leaderboard kıyaslarında "metadata kullanıldı" notu zorunlu (kart başlığı (iv)).

---

## 6. Adalet kolu B384 ve K s3,s4 (bilgi; karar üretmez)
- **B384:** 0.7302 / 0.7014 / 0.7032 → **0.7116 ± 0.0162** (YEŞİL [0.62, 0.80]). Δ_ö,rakip = **+1.55** (k 2/3; beklenti +0.5 … +2.5 → içinde) → **R1 "önbellek rakibe de yarıyor — protokol bulgusu (A12)"**. Sağlık: tam süre oranı 1 345 / 1 081 = 1.24 (1.0–1.4 ✓). Δ_LA@384 (K − B384) = **+6.82** (beklenti +3.5 … +7.0 → içinde) → LA-kayıp katkısı 384'te de var. ΔLA_ref384 = +0.90 (3/3) < +1.0 → K için 384'te "post-hoc eşik kaymasına eşdeğer" etiketi (256'daki ΔLA_ref ile aynı tablo).
- **Makale için önemli sonuç:** rakip 256 önbellekle 0.6961 değil, 384 önbellekle **0.7116**. "Rakibi geçer" Δ'larının hepsi B384'e göre yazılmalı (ön-kayıtlı iddia 1). Örneğin K − B384 = +6.82, K − baseline256 = +8.37.
- **K s3,s4:** 0.7774 / 0.7655. K n=5 = 0.7764. Δ_kaynak₅ (K − H01) = +1.19, k 4/5 → etiket "n=5'te tutarlı" (kural: ≥ +1.0 ve k ≥ 4/5) **mekanik olarak sağlanıyor**. Ancak p = 0.348 ve s4 −3.14. n=3'teki +2.28'den belirgin düşüş var. Makalede "kaynak ayrıntısı" cümlesi n=5 değeriyle (+1.2) ve "seed'e duyarlı" notuyla yazılmalı. Δ_çöz₅ (H05 − K) = +0.48 (p = 0.67) → "384 girdi BAcc'ye katkısız" (E2) n=5'te de geçerli.

---

## 7. Bulunan tutarsızlıklar (bilgi; hiçbiri kararı değiştirmiyor)
1. **Yaş-eksik sayıları:** kart ve `data_manifest.md` "train 48, val 9" diyor. CSV'ler **train 40, val 17** (toplam 57 aynı; manifest bölümler arasında yanlış dağıtmış). Birim kontrol K1c bunu zaten not etmiş. GEÇERSİZ eşiği (%2) bu yüzden etkilenmiyor. Manifest düzeltmesi veri-hazırlayıcı/şef işi.
2. **"Mutlak val_bacc > 0.84" kuralının iki uygulaması:** kuyruk `aralik` ortalamaya (geçti), ikincil betik max seed'e (İNCELE) bakıyor. Kart metni belirsiz. Tahlil tutucu okumayı aldı (§2a). Sonraki kartlarda "her seed" ya da "ortalama" açıkça yazılmalı.
3. **Kuyruk `tavan` / `sure_orani` "veri yok" uyarıları** (H05 kuyruk-dışı referans). Bu yüzden kuyruk İNCELE'yi yakalamadı; yakalayan ikincil betik oldu. Yedek-mod beklenti dosyalarında referans kolları kuyruk-dışıysa kuralın ikincil betiğe devredildiği açıkça yazılmalı.
4. **Birim kontrol K1b yasak listesi** `label*` ve `image_id`'yi içermiyor (kartta var). `meta_config.json` öznitelik listesi bunları içermediği için sonuç değişmiyor; liste tamamlanmalı.
5. **Makine damgası:** H01 s0–s2 (tur-1 yeniden-2/tur-2 dönemi), H01/H05 s3,s4 (tur3b), K s3,s4, B384 ve H09 s0,s1 aynı `makine` = `2f7f46b4c297`. Kapı (a)'nın gerekçesi "H01 s0–s2 tur-1 VM'inde" idi. Damga konteyner adı olduğundan VM kimliği olarak kesin değil, ama "farklı VM" varsayımını desteklemiyor. d_H01'in seed etkisi olma olasılığı artıyor (§2b). Kapı kararı ön-kayıtlı ve geriye dönük değişmez.
6. **Metadata-tek iki değer** (0.3322 yerel / 0.3298 Colab): betik aynı. Fark büyük olasılıkla sklearn sürümünden (doğrulanmadı). Makalede tek değer (yerel, tekrar üretilebilir) ve "±0.3 puan ortam farkı" notu kullanılmalı.
7. Kart bütçe tahmini (yedek mod 0.80 sa/koşum) ölçülenin (0.93) altında. Tam eğitim oranı 1.19 kart sınırı içinde.

## 8. Orkestratöre devir notları
1. `hipotezler/H09.md` Sonuç bölümü dolduruldu (İNCELE-kapandı önerisi). Ön-kayıtlı bölümlere dokunulmadı. M1 kanıtı §1'de.
2. Günlük/SIRALAMA (şef): H09 "İNCELE-kapandı → mekanik açıklamalı (DF yoğunlaşması)". Durma sayacı kararı §5a (öneri 0/2; lafzi alternatif K5). H10/H08b askıda.
3. Başarısız denemeler/sınırlılıklar: §4 "Öğrenilen", §3b kısayol yorumu, §5c test kayması.
4. KURULUM §3 #5'e B384 notu (+1.55, R1) eklenmeli (şef/rakip-kurucu).

---

## Ek A — Kısayol denetimi betiği (bu tahlilde koşuldu; yalnız train.csv/val.csv)
Koşum: `python <betik> <WS>` (`C:/Users/1esma/.venvs/isic34-rakip`, yerel sklearn). Kodlama `varyantlar/h09-metadata-fuzyon/kos.py:MetaKodlayici` ile birebir (μ/σ ve sözlük train'den; 'unknown'/boş → eksik). Çıktılar §3b'de. Çekirdek:
```python
tr = pd.read_csv("data/splits/train.csv", keep_default_na=False, dtype=str); va = ...("val.csv")
Xtr, Xva = kodla(tr), kodla(va)                      # 18 öznitelik, H09 ile aynı
LogisticRegression(max_iter=5000, class_weight="balanced").fit(Xtr, tr.dataset)        # (1) metadata -> dataset
LogisticRegression(...).fit(eksiklik_bayraklari(Xtr), tr.dataset)                      # (1b) [yas_eksik, cinsiyet_yok, konum_yok]
LogisticRegression(...).fit(onehot(tr.dataset), tr.label_idx)                          # (2) dataset -> sinif
LogisticRegression(...).fit(Xtr, y) vs .fit(np.c_[Xtr, onehot(tr.dataset)], y)        # (3) metadata (+dataset) -> sinif
mutual_info_score(label, dataset), (label, M), (dataset, M)   # (4) plug-in, bit
# (5) DF profili: konum/cinsiyet/dataset sayimlari; P(DF | lower extremity & female) train = 38/980 = 0.039 (P(DF) = 0.0115)
```
