# K5 Ön-Kayıt Protokolü — Kilitli Test Değerlendirmesi (konu 3.4, ISIC 2018 Task 3)

*Yazan: deney-yürütücü, şefin K5 kararlarıyla (`orkestrasyon_durumu.md` "K4c/4d tur4 KARAR" satırı ve şef K5 görevi), **2026-12-03, test kilidi açılmadan ÖNCE**. Bu dosyanın sha256'sı ve mtime'ı şef tarafından `orkestrasyon_durumu.md`'ye yazılır. **DEĞİŞTİRİLEMEZ:** düzeltme/ekleme yalnız dosya sonuna "Ek-N (tarih, gerekçe)" olarak yazılır; ön-kayıtlı bölümler silinmez, üstü çizilmez. Test açıldıktan sonra yazılan her ek, test sonucunu görmüş biri tarafından yazılmış sayılır ve makalede beyan edilir (D1).*

*Bu belge yazılırken: `data/splits/test.csv` içeriği okunmadı, test görüntüsü açılmadı, hiçbir `metrics.json`'da `test_` anahtarı yok (`scripts/k5_birim_kontrol.py` K6). Test metadata'sının varlığı yalnız `data/data_manifest.md`'den alındı (§8).*

---

## 0. Durum ve şef kararları (aynen)
1. **Durma sayacı 2/2** (tur 4'te TUT yok; H09-384 İNCELE-kapandı) → K5. **TUT zinciri:** baseline (rakip, 256 önbellek) → H01 la-kayıp (İNCELE-kapandı, tur-2 ebeveyni) → H05 (TUT). **K** = `h05-abl-a-onbellek384-img224` (H05 ablasyon kolu; val'de H05'ten iyi, 0.48× süre). **H09-384** (İNCELE-kapandı). **B384** = `baseline-onbellek384` (adalet kolu).
2. **K5 ablasyon kuyruğu `k5a`** (val; test'ten ÖNCE): (a) **B384-meta** `baseline-onbellek384-meta` = B384 + H09 metadata dalı (düz CE, 224, onbellek_384), s0–s2; (b) **H09@K** `h09-metadata-fuzyon` (img 224, la_tau1, onbellek_384), s0–s2 — tur4a/tur4b satırlarıyla birebir aynı komut; (c) **konum-maskeli değerlendirme** (eğitimsiz). Kademeli: duman → ön-uçuş (+ referans kolları `ebeveyn-b384-onucus`, `ebeveyn-k-onucus`) → tam. Beklenti `kuyruk/k5a.beklenti.json` jsonl'den önce yazıldı.
3. **Test değerlendirme betiği** `scripts/k5_test_degerlendir.py`: dondurulmuş val-seçimli `ckpt/best.pt`, yeniden eğitim yok, resmî ISIC 2018 Task 3 Test (1 512).
4. Bu belge.
5. Birim kontrol `scripts/k5_birim_kontrol.py`.

## 1. Test'e girecek kollar (dondurulmuş; değiştirilemez)
Birincil seed'ler **s0–s2**; s3,s4 olan kollarda s3,s4 **ikincil** (n=5 satırı). Kaynak koşum = `runs/<id>` (aşama 3, `tam_protokol` 1, `.done` rc=0); ckpt sha256'ları `sonuclar/k5-ckpt-listesi.csv`'de (bu belgeyle aynı anda üretildi; test öncesi her ckpt bu kayıtla eşleşmeli — R2).

| Kol | Varyant | Kaynak koşumlar (s0 / s1 / s2 [/ s3 / s4]) | val_bacc (n=3, seçim) | Rol |
|---|---|---|---|---|
| baseline256 | `baseline` | 20261201-133702 / -135513 / -141326 | 0.6961 ± 0.0069 | rakip (yayımlanmış protokol; replikasyon YEŞİL) — ikincil satır |
| B384 | `baseline-onbellek384` | 20261203-080234 / -082524 / -084813 | 0.7116 ± 0.0161 | **P1 referansı** (adil rakip: aynı önbellek) |
| H01 | `h01-la-kayip` | 20261202-115232 / -121201 / -123126 / 20261203-054234 / -060321 | 0.7570 ± 0.0178 | zincir (ikincil) |
| H05 | `h05-cozunurluk-384` | 20261202-174254 / -183059 / -191806 / 20261203-040604 / -045435 | 0.7717 ± 0.0050 | zincir ucu (TUT) — ikincil |
| K | `h05-abl-a-onbellek384-img224` | 20261203-002821 / -005157 / -011449 / -071607 / -073933 | 0.7798 ± 0.0105 | **P1 adayı** (görüntü-tek) |
| H09-384 | `h09-metadata-fuzyon-384` | 20261203-091024 / -100713 / -123538 | 0.8277 ± 0.0138 | ikincil (İNCELE-kapandı; metadata) |
| B384-meta | `baseline-onbellek384-meta` | k5a s0–s2 (henüz yok) | — | **P2 referansı** (çok-modlu adil rakip) |
| H09@K | `h09-metadata-fuzyon` | k5a s0–s2 (henüz yok) | — | **P2 adayı** (çok-modlu) |

- Kaynak koşum kimlikleri yukarıdadır (tarih öneki 2026120x; tam adlar `sonuclar/k5-ckpt-listesi.csv`). k5a koşumlarının kimlikleri kuyruk bitince Ek olarak yazılır (seçim değil, kayıt: her seed için tek tam koşum vardır).
- **Seçim val'de dondu:** hiçbir kol, seed, epoch veya eşik test sonucuna göre eklenmez/çıkarılmaz/değiştirilmez. Kollardan biri teknik nedenle değerlendirilemezse (ckpt kaybı) satır "değerlendirilemedi" yazılır; yerine başka koşum konmaz.

## 2. Birincil karşılaştırmalar (Holm, m = 2)
- **Ana metrik:** test **BAcc** (resmî ISIC 2018 Task 3 metriği: argmax → 7 sınıfın recall ortalaması; `rakip_kos.metrikler`).
- **P1 = K vs B384** — görüntü-tek, aynı önbellek (onbellek_384), aynı 224 girdi; adil rakip kıyası. (Fark: LA-kayıp τ=1.)
- **P2 = H09@K vs B384-meta** — çok-modlu adil kıyas (ikisi de aynı metadata dalı; fark: LA-kayıp τ=1).
- Eşleştirme: aynı seed (s0↔s0, s1↔s1, s2↔s2), aynı test görüntüleri.

## 3. İstatistik
**(i) Rapor (D2):** seed-eşleştirilmiş fark Δ_s = BAcc(V, s) − BAcc(R, s), s ∈ {0,1,2}; ort ± std (ddof=1), n=3; eşleştirilmiş t-testi (iki yanlı, df=2) p — yalnız rapor.

**(ii) Karar ölçütü — görüntü-düzeyi eşleştirilmiş bootstrap:**
- İstatistik (tam test kümesinde nokta tahmini ve her yeniden örneklemde): **Δ = (1/3) Σ_s [BAcc(V_s) − BAcc(R_s)]** — her seed'in BAcc'si **ayrı** hesaplanır; 3 seed'in softmax'ı **ortalanmaz** (ensemble değil).
- Yeniden örnekleme: **B = 10 000**, **sınıf-tabakalı** (her gerçek sınıf c için o sınıfın n_c test görüntüsünden yerine koyarak n_c indeks; sınıf sayıları sabit, BAcc her örneklemde tanımlı), RNG `numpy.random.default_rng(20261203)`; aynı 10 000 indeks kümesi **altı tahmin dosyasının hepsine** (V_s0..2, R_s0..2) ve **P1 ile P2'ye** birlikte uygulanır (eşleştirilmiş).
- %95 GA: yüzdelik (2.5 – 97.5). İki yanlı bootstrap p = min(1, 2 · min[(1 + #{Δ* ≤ 0})/(B + 1), (1 + #{Δ* ≥ 0})/(B + 1)]).
- **Holm (m = 2, α = 0.05):** p'ler sıralanır; küçük p'li hipotez **%97.5 GA** (alt sınır = 1.25. yüzdelik) ile, o reddedilirse ikincisi **%95 GA** (alt sınır = 2.5. yüzdelik) ile sınanır; ilki reddedilmezse ikincisi de reddedilmez. "Holm-düzeltilmiş GA alt sınırı" = sırasına göre bu yüzdeliktir. (Yüzdelik ile p'nin ayrık-örneklem uyuşmazlığında GA kuralı geçerlidir.)
- **GEÇTİ (A) — her P için:** Holm-düzeltilmiş GA alt sınırı **> 0** **ve** Δ (tam test nokta tahmini) **≥ +1.0 puan** **ve** kırmızı bayrak yok. Eşikler gevşetilmez.
- **Rakip yayımlanmış protokol satırı (ikincil, düzeltmesiz):** K − baseline256 ve H09@K − baseline256, aynı bootstrap; etiket "önbellek farkı dahil" (rakip 256 önbellekle; SIRALAMA Tur 4 adalet kolu iddia 1). H09@K − baseline256 ayrıca "çok-modlu; rakip görüntü-tek" etiketi taşır.

**Kırmızı bayraklar (herhangi biri → ilgili P için A verilmez; R1–R3 test sonuçlarını geçersiz kılar):**
- **R1 boru hattı:** test oturumunda, test'ten önce, aynı cihaz/sayısal yolla (§4) `--split val` yeniden-üretimi baseline256 s0, K s0, H09-384 s0 için **|ΔBAcc| ≤ 1e-6** vermezse test açılmaz.
- **R2 ckpt:** değerlendirilen ckpt sha256'sı `sonuclar/k5-ckpt-listesi.csv` (k5a kolları için Ek kaydı) ile aynı değil.
- **R3 veri:** test.csv sha256 ≠ `296ef2363bbbf398d130494c49637bb2c3ef10aef62097323105657e9072e855` (manifest) ya da n ≠ 1 512.
- **R4 tavan:** herhangi bir tek modelin test BAcc'si **> 0.885** (Codella 2019 Tab. 2, resmî test 1.'si — ek veri + ensemble; `notlar/literatur-cipa.md` §4) → KIRMIZI, sızıntı soruşturması.
- **R5 tutarsız kazanç:** Δ_test > Δ_val + **4.0** puan (çıpa §5 "> +4" mantığı; Δ_val = aynı kolların val seed-eşleştirilmiş farkı) → İNCELE.
- **R6 hijyen:** `test_` anahtarı `-test` son ekli olmayan bir varyantta (sözleşme satır 100).

## 4. Test yürütme prosedürü (tek açılış)
1. **Ön-koşullar:** (a) `k5a` bitti, 6 tam koşum `.done` rc=0 ve ckpt'leri mevcut (k5a ckpt zip'i / Drive `MyDrive/isic34_sync_k5a`); (b) k5a val okuması (§5a) yazıldı; (c) `python scripts/k5_birim_kontrol.py` rc=0; (d) bu belge mevcut.
2. **Cihaz / sayısal yol (birincil):** Colab **T4, `--cihaz cuda`, AMP açık** (val seçimiyle aynı: float16 autocast + channels_last). Gerekçe: yerel CPU float32 değerlendirmesi kaynak val tahminlerinin %99.9'unu yeniden üretir, ama GPU fp16'da eşit-sınırda kalan örneklerde argmax değişebilir (baseline256 s0: 1/1 504 örnek, kaynakta MEL = BKL = 0.4924; `sonuclar/k5-val-yeniden-uretim.csv`). Test bu yüzden seçimle aynı sayısal yolda yapılır.
3. **R1 kanıtı aynı oturumda:** `k5_test_degerlendir.py degerlendir --split val --cihaz cuda` (onbellek ve jpeg yolları) → `sonuclar/k5-val-yeniden-uretim-gpu.csv`; üç kolda ≤ 1e-6.
4. **Kilit açılışı:** şef `data/splits/test.csv`'yi oturuma koyar; komutlar `python scripts/k5_test_degerlendir.py plan --cihaz cuda --veri-kok <veri>` çıktısıdır (her kaynak koşum için bir `kosum.py --varyant <ad>-test --seed <s> --ebeveyn <kaynak>` satırı; `--kilit-ac K5-TEST-TEK-ACILIS`). Bütün kollar (birincil + ikincil seed'ler) **aynı oturumda, tek seferde** koşulur. Görüntü yolu: JPEG → `onbellek_olustur._isle` (kaynağın önbellek boyutu, BICUBIC) → kaynağın değerlendirme dönüşümü (val'de önbellek yoluyla bit-bit eşdeğer; K3b/K3c). Ayrı test önbelleği üretilmez (gerekmez).
5. **Sonuç ne olursa olsun yazılır** (`leaderboard.py` validation ve test ayrı; `sonuclar/k5-test-sonuc.csv`; bootstrap çıktısı). Betik aynı kaynak için ikinci başarılı test koşumunu `--ikinci-acilis-beyan` olmadan reddeder.
6. **Test sonrası arama yasağı:** test sonucunu gördükten sonra hiçbir kol/seed/epoch/eşik/ön-işleme/TTA/kalibrasyon değiştirilip yeniden test edilmez. Yapılırsa (ör. hata düzeltmesi) yeni koşum "**test seti şu kararda görüldü**" beyanıyla ayrı satır olur, birincil karar değişmez ve makalede açıkça yazılır (D1; dongu-pipeline "Test kilidi: ikinci açılış = makalede beyan zorunlu").
7. Bir kolun test değerlendirmesi teknik hatayla yarım kalırsa (rc≠0) aynı kaynak ckpt ile **aynı komut** yeniden koşulabilir (sonuç görülmeden; hata log'la belgelenir) — bu "ikinci açılış" sayılmaz yalnız `metrics.json` hiç yazılmamışsa.

## 5. İkincil analizler (ön-kayıtlı; karar üretmez, düzeltmesiz, "keşif" etiketli)
**5a. k5a val okuması (test'ten önce; `tahlil` rolü):**
- B384-meta: val ort ± std; **Δ_meta,rakip = B384-meta − B384** (seed-eşleştirilmiş); beklenti bandı [0.70, 0.80] (k5a.beklenti aşama 3 gerekçesi), 0.80–0.84 SARI → DF kırılımı zorunlu.
- H09@K: H09 kartının **ana mod** kuralları (Δb, Δ5, k, ΔAUC, İNCELE eşikleri +4.0 / 0.84 her seed) mekanik uygulanır ve **etiket** olarak raporlanır; K5'te yeni tur açılmaz, durma sayacı değişmez, TUT zinciri değişmez.
- **Konum-maskeli** (`sonuclar/k5-konum-maskeli*.csv`): metadata'lı her koşumda tam / tüm-maskeli / yaş / cinsiyet / konum maskeli val BAcc, DF recall, DF→NV. Okuma: konum maskelenince DF recall'u ebeveyn düzeyine (H05 0.667; K 0.745; B384 0.510) yaklaşıyorsa "DF kazancı konum üzerinden" (tahlil-tur4 §3a mekanizmasının model düzeyi doğrulaması).
**5b. Test ikincilleri:** makro AUC; MEL ve DF recall; sınıf AUC'leri; ECE/NLL. **Resmî val tutarlılığı:** `resmi_val_pred.csv` (193; metadata yok → H09 kollarında tüm-eksik kodlama) BAcc sıralaması ile test sıralamasının Spearman uyumu (rapor). **Karşılaştırmalar (bootstrap, düzeltmesiz):** H09-384 − H05 (384'te metadata etkisi), H09-384 − H09@K (metadata modelinde çözünürlük; tek fark `--img`), H09@K − K (224'te metadata etkisi), B384-meta − B384 (rakipte metadata etkisi), B384 − baseline256 (önbellek R1), K − H01 (kaynak ayrıntısı), H01 − baseline256 (LA); H01/H05/K için n=5 satırı (s3,s4 dahil; s3,s4 val'de başka oturumda koşuldu — not).
**5c. Metadata kolları test özel (H09 Ablasyon (d)):** her metadata'lı test koşumunda **tam** ve **tüm-maskeli** BAcc (iki satır), yaş/cinsiyet/konum-maskeli BAcc; **yaş-eksik alt grubu** (test'te ≈ 282/1 512) ayrı BAcc/acc; `age = 0` sayımı (train'de 39 satır z = −3.05 olarak kodlandı; kodlama değiştirilmez, sayım raporlanır). Kaynak alt grupları (`dataset`; yalnız rapor, modele girmez): özellikle **external (316)** — alan kayması.

## 6. Üç çıkış (dongu-pipeline K5 §3; tahlilci karar taslağı `sonuclar/karar.md`, kullanıcı seçer)
- **A. GEÇTİ:** P1 ve/veya P2, §3 (ii) ölçütünü sağlar (Holm-düzeltilmiş GA alt sınırı > 0, Δ ≥ +1.0, kırmızı bayrak yok) → *iyileştirme makalesi*. P1 geçerse tez görüntü-tek; yalnız P2 geçerse tez "çok-modlu (metadata) kurulumda"; resmî leaderboard kıyaslarında "metadata kullanıldı" notu zorunlu.
- **B. GEÇEMEDİ, ANLAŞILDI:** P1 ve P2 geçmez ama neden mekanizma düzeyinde açıklanır (ör. val→test kayması: LA önseli train dağılımına göre, test sınıf oranları farklı; external kaynak; varyans > etki; metadata eksiklik kayması) → *analiz / negatif-sonuç makalesi*.
- **C. TEKRARLANAMADI:** rakip replikasyonu SARI/KIRMIZI'ya düşerse (R1–R3 boru hattı geçersizliği ya da rakibin test BAcc'si literatür bandının dışında kalıp protokol farkıyla açıklanamazsa) → *tekrarlanabilirlik raporu* veya durdurma.

## 7. Bütçe (GPU-saat; T4)
| Kalem | Tahmin | Kaynak |
|---|---:|---|
| Kalan (tur 4 sonu) | **29.7** | `gunluk/deney-gunlugu.md` |
| k5a kurulum (yeni VM: veri ~0.15 + onbellek_384 ~0.05 + onbellek_256 ~0.03) | ≈ 0.25 | tur4y-r ölçümü |
| k5a duman 2 × ~70–140 s | ≈ 0.06 | tur4y duman (B384 69 s, H09-384 139 s) |
| k5a ön-uçuş 8 × ~270–300 s (K-onucus 274–288 s; H09 ≈ 1.1×) | ≈ 0.65 | tur3 K ön-uçuş |
| k5a tam 6 × ~1 350–1 500 s (B384 1 321–1 359 s; K 1 345–1 397 s; H09 ≈ 1.0–1.1×) | ≈ 2.45 | tur3-v2 / tur4y |
| GPU val yeniden-üretimi + konum-maskeli (eğitimsiz) | ≈ 0.10 | tahmin |
| **k5a toplam** | **≈ 3.5** (aralık 3.1–3.8) | |
| Test değerlendirmesi: 30 kaynak koşum (21 görüntü-tek × ~1 dk + 9 metadata'lı × 5 mod × ~1 dk; JPEG çözümü 2 CPU) | ≈ 0.5–0.9 | yerel CPU ölçümünden ölçekleme (§4; GPU'da model süresi ihmal, JPEG çözümü baskın) |
| **K5 toplam** | **≈ 4.0–4.7** → kalan ≈ 25 | |

## 8. Test metadata durumu (manifest düzeyi; test.csv içeriği okunmadı)
- `data/data_manifest.md`: `splits/test.csv` sütunları train/val ile **aynı** (`image_id, label, label_idx, lesion_id, grup_id, diagnosis_confirm_type, dx_type, age, sex, localization, dataset, yol`); kaynak Dataverse HAM10000 test metadata'sı (`raw/Dataverse_ISIC2018_Task3_Test_GroundTruth.csv`, sha256 manifestte). Eksiklik: **age 282 / 1 512** (≈ %18.7), sex / localization / dataset **1** eksik. Train'de görülmeyen kaynak: **external 316**.
- Sonuç: **H09 kolları test'te metadata'LI değerlendirilir** (aynı kodlayıcı: μ/σ ve konum sözlüğü yalnız train.csv; eksik/train-dışı → eğitimdeki eksik kodlaması). Metadata'sız kalma durumu yok; eksiklik kayması §5c'deki maskeli ve yaş-eksik satırlarıyla raporlanır. `resmi_val` (193) metadata'sızdır (yalnız rapor).

## 9. Boru hattı kanıtları (bu belgeyle birlikte)
- `scripts/k5_test_degerlendir.py` (test + doğrulama), `scripts/k5_konum_maskeli.py`, `scripts/k5_kuyruk_olustur.py`, `scripts/k5_birim_kontrol.py`, `varyantlar/baseline-onbellek384-meta/`.
- `sonuclar/k5-val-yeniden-uretim.csv` (yerel CPU), `sonuclar/k5-ckpt-listesi.csv`, `sonuclar/k5-birim-kontrol.txt`, `sonuclar/k5-konum-maskeli.csv`.
- Colab: `colab/k5a_baslat.sh`, `colab/isic34_ws_paket_k5.zip`, `colab/isic34_k5_dogrulama_ckpt.zip`.

---
## SAPMA-1 (2026-12-04, test AÇILMADAN önce; kullanıcı kararı — eklenti, yukarıdaki metin değiştirilmedi; ek öncesi sha256 59271221…)
**Tetik:** R1 (§ kırmızı bayraklar) iki GPU denemesinde tutmadı. (1) k5a, cudnn.benchmark kapalı: K s0 ve H09-384 s0 birebir (fark 0, 1504/1504); baseline256 s0 0.691898 vs 0.692891 (−9.9e-4, 1 görüntü: ISIC_0031890, kaynakta p_MEL = p_BKL = 0.492360, marj 0). (2) k5a-v2, benchmark açık (tek ön-kayıtlı tekrar): baseline256 −1.4e-4, K −1.4e-4, H09 birebir; jpeg≠onbellek sha → benchmark çalıştırmalar arası belirlenimsiz. Arşiv: `sonuclar/arsiv_R1-benchmarksiz_k5a-val-yeniden-uretim-gpu.csv`, `sonuclar/k5-val-yeniden-uretim-gpu.csv` (k5a-v2).
**Seçenekler** (kullanıcıya soruldu): belirlenimci yol + sapma kaydı / baseline256'yı R1'den çıkar / R1 aynen → çıkış C. **Kullanıcı: belirlenimci yol + sapma kaydı.**
**Değişiklik:**
1. Test (ve onu önceleyen R1 kanıtı) `cudnn.benchmark=False`, `cudnn.deterministic=True`, T4 cuda + AMP ile yapılır (`k5_test_degerlendir.py`).
2. R1 (değiştirilmiş): K s0 ve H09-384 s0 için **|ΔBAcc| ≤ 1e-6 aynen**. baseline256 s0 için: argmax farkı olan **her** örneğin kaynak olasılık marjı (en yüksek iki olasılık farkı) **< 1e-3** olmalı ve farklı örnek sayısı ≤ 2; aksi halde test açılmaz.
3. Bu sapma makalede (deney kaydı / sınırlılıklar) raporlanır. Diğer tüm eşikler (R2–R4, GEÇTİ ölçütü, Holm, bootstrap) değişmedi.
