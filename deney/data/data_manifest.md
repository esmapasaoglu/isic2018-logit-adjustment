# Veri Manifesti — ISIC 2018 Task 3 (lezyon teşhisi, 7 sınıf) (3.4 / med-4)

İndirme komutu (WS kökünden):
`env/.venv-veri/Scripts/python.exe -I scripts/veri_indir.py --hedef data --baglanti 16`
Tarih: 2026-12-01 · Hedef makine: yerel Windows 11 Pro (yalnız indirme/denetim/split; eğitim Google
Colab'da) · Ortam: `WS/env/.venv-veri` (Python 3.12.10; paketler `env/KURULUM.md` "Yerel veri ortamı").
Colab: `python veri_indir.py --hedef /content/data`. Aynı resmî URL'lerden indirir ve betikte sabitlenmiş
SHA256'larla doğrular, uyuşmazlıkta çıkış kodu 1 verir.

Denetim komutları (sırayla):
`scripts/veri_denetim.py --veri data` → `data/denetim/denetim.json`, `goruntu_listesi.csv`, `phash_ciftler.csv`
`scripts/yakin_kopya_dogrula.py --veri data --phash-esik 10` → `data/denetim/yakin_kopya.json`, `phash_ciftler_dogrulanmis.csv`
`scripts/split_olustur.py --veri data --seed 42 --val-oran 0.15` → `data/splits/*.csv`, `data/splits/isic2018_seed42.json`
Bu belgedeki bütün sayılar `data/data_manifest.json` dosyasında makinece okunur biçimde de duruyor.

**Kaynak URL notu:** Eski adres `https://isic-challenge-data.s3.amazonaws.com/2018/<dosya>` 2026-12-01'de
~400 baytlık bir HTML "This file has moved" sayfası döndürüyordu. Resmî yeni adres
`https://isic-archive.s3.amazonaws.com/challenges/2018/<dosya>` (challenge.isic-archive.com/data sayfasındaki
bağlantılar da bunu gösteriyor). Metadata kaynağı Harvard Dataverse doi:10.7910/DVN/DBW86T (HAM10000,
sürüm 4.0, `api/access/datafile/<id>?format=original`).

## Bütünlük

Toplam 11 veri dosyası (raw) indirildi, 3 247 370 107 bayt. Hepsi hem sunucu hash'iyle hem de sabitlenmiş SHA256 ile eşleşiyor (11/11).
Sunucu hash'i ISIC S3 için ETag'dir. Tek parçalı yüklemede ETag dosyanın MD5'idir. Çok parçalı yüklemede
md5(parça md5'leri)-N biçimindedir ve parça boyu 50 MiB (52 428 800 bayt) olarak doğrulandı. Dataverse
dosyalarında API'nin yayımladığı MD5 kullanıldı. ISIC sitesi ayrıca bir hash yayımlamıyor (sayfada MD5/SHA yok).

| dosya | boyut (bayt) | sunucu hash (resmî) | eşleşme | SHA256 (ölçülen, betikte sabit) |
|---|---:|---|---|---|
| ISIC2018_Task3_Training_Input.zip | 2771732744 | `s3etag:9b312b624f6fac8bc3b8356e6cc68d75-53` | ✓ | `4151b6de5e31eb21586732d2dc0df047737501d5f5333cb52b071ad704364cc0` |
| ISIC2018_Task3_Training_GroundTruth.zip | 36681 | `s3etag:8302427e4ce0c107559531b9f444abe9` | ✓ | `33e8d4f1eac869facaaf309d2c04be0faedbe0dc0402d887c12326322cf72339` |
| ISIC2018_Task3_Training_LesionGroupings.csv | 492996 | `s3etag:9517b6aa6902d6c27e234bac8279a64a` | ✓ | `b0352393dc54843e39a7c108781c54cc8a0ef282240330ac239a88c46ea0cc0f` |
| ISIC2018_Task3_Training_Supplement.csv | 358193 | `s3etag:87c2eca78d6f9c1f95c5fa62bbf8cf14` | ✓ | `b22643055840ee031a98e797f49542ef369aa2f03799a523d90c8404870bf299` |
| ISIC2018_Task3_Validation_Input.zip | 53292381 | `s3etag:f626fc95af27e90ad49bea1fc5436696-2` | ✓ | `a6517ff488d7ac46c799bfe39718ec9ea6bdab78283c6d75e468b511b1d469a8` |
| ISIC2018_Task3_Validation_GroundTruth.zip | 7619 | `s3etag:1e5e1ce4872b0e0e3409b4657533606c` | ✓ | `de4a775ef3ed0b041712f8d89e8f35e5d74bbf4f51a378726bad03c4aeba472d` |
| ISIC2018_Task3_Test_Input.zip | 420586171 | `s3etag:4692ad660f5ded7adaac06621445d582-9` | ✓ | `aa90bd5308259bf5fdcc6048b09dd70416d527d1200e5148aef8ae94f8678b60` |
| ISIC2018_Task3_Test_Supplement.csv | 52519 | `s3etag:6277c4538a1490d422c2a64ce16f4eeb` | ✓ | `a64317b08f64f29daadde9431cb6cb64215ffa6ce31106243d076a8199b87428` |
| ISIC2018_Task3_Test_GroundTruth.zip | 12202 | `s3etag:8f569bac0205fa0f70575026e8c27223` | ✓ | `461561de4d490b9f44bd6f2efd87046cd91ac7ee430ef8e97443c7c33b2912ce` |
| HAM10000_metadata.csv (Dataverse id 4338392) | 690218 | `md5:8f85fb1aa29d80a2797247e434deb79d` | ✓ | `de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3` |
| Dataverse_ISIC2018_Task3_Test_GroundTruth.csv (Dataverse id 6924466) | 108383 | `md5:2b5663aacc9644740f27e355cf7f369a` | ✓ | `40ec93c1a1264586cd1a3b636b2fbc2c46c7c4c17eb5c05115939c045ffa7896` |

Açılmış veri (`data/isic2018/`, diskte ölçüldü: `find … | wc -l`, `du -sh`, Python `stat`):

| resmî bölüm | klasördeki dosya | jpg | jpg toplam bayt | `du -sh` | GT satırı | okunamayan/bozuk | çözünürlük | renk |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Training_Input | 10017 | 10015 | 2 770 215 559 | 2.7G | 10015 | 0 | 600×450: 10015 | RGB: 10015 |
| Validation_Input | 195 | 193 | 53 254 597 | 52M | 193 | 0 | 600×450: 193 | RGB: 193 |
| Test_Input | 1514 | 1512 | 420 372 390 | 405M | 1512 | 0 | 600×450: 1512 | RGB: 1512 |

Klasörlerde jpg dışındaki dosyalar yalnız `ATTRIBUTION.txt` ve `LICENSE.txt`. `data/isic2018/` toplamı
11 741 dosyadır (3 görüntü klasörü, 3 GT klasöründe 3'er dosya ve 6 `.acildi_*.ok` işaret dosyası).
`raw/` 3.1G, `isic2018/` 3.1G. Okunamayan görüntü taraması her dosyada `PIL.Image.verify()` ve ardından
tam `load()` ile yapıldı (kesik JPEG'i de yakalar). GT ile görüntü eşleşmesi tam: "GT var, görüntü yok" 0,
"görüntü var, GT yok" 0, her üç bölümde. GT CSV'leri tek-sıcak, tekrar eden id 0.
HAM10000_metadata ile GT tutarlı: lesion_id uyuşmazlığı 0 (LesionGroupings'e karşı), dx uyuşmazlığı 0.
Dataverse test GT'si ile resmî test GT'si arasında 1512/1512 id eşleşiyor, dx uyuşmazlığı 0.

## Split

**Test GT durumu:** Resmî test GT'si herkese açık ve programatik olarak indirildi (ISIC S3 + Dataverse,
1512 satır). Alternatif bir test ayrımına gerek kalmadı.

| bölüm | örnek | lezyon | kaynak | kullanım |
|---|---:|---:|---|---|
| `splits/train.csv` | 8511 | 6349 | resmî Training'den, seed=42, oran 0.85 | eğitim |
| `splits/val.csv` | 1504 | 1121 (1120 grup) | resmî Training'den, lesion_id gruplu + sınıf tabakalı, seed=42, oran 0.15 (gerçek 0.1502) | **model seçimi / HP araması / erken durdurma** |
| `splits/resmi_val.csv` | 193 | — (yayımlanmamış) | resmî ISIC 2018 Validation | ikincil rapor kümesi, seçimde **kullanılmaz** |
| `splits/test.csv` | 1512 | 1223 | resmî ISIC 2018 Test + resmî GT | **KİLİTLİ — K5'e kadar okunmaz** (`splits/TEST_KILITLI.txt`) |

**Yöntem:** `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` (sklearn 1.9.1). Gruplama
`lesion_id`'ye göre yapıldı (`ISIC2018_Task3_Training_LesionGroupings.csv`, bir de doğrulanmış kopya
birleştirmesi var, aşağıda). Tabakalama 7 sınıfa göre. 0, 1 ve 2 numaralı katların birleşimi val oldu
(3/20 = %15). Bu, tek bir 1/7'lik kat yerine tam %15 oranı veriyor ve her kat ayrı ayrı tabakalı olduğu için
birleşim de tabakalı kalıyor. val/train sınıf payı oranı 0.982–1.012 aralığında (en büyük göreli sapma %1.8,
DF ve VASC sınıflarında). Betik deterministik: iki ayrı koşum bayt düzeyinde aynı CSV'leri üretti.
CSV sha256 değerleri `splits/isic2018_seed42.json` dosyasında. Koşumlar split'i yeniden üretmez, bu
dosyaları okur ve hash'leri doğrular:
- train.csv `0d5c2a689617e8c3fef88dd22a543d8d0339e0d285bc19cc6c6eeb0535a76e79`
- val.csv `686b131ab85f0b3d77a7435db9d7125efc0931a804fa3e956286d826c9738901`
- resmi_val.csv `74b384aeef5c2c5e844020aee39e889779de94bdfbcb720ee0fae77371155562`
- test.csv `296ef2363bbbf398d130494c49637bb2c3ef10aef62097323105657e9072e855`

CSV sütunları: `image_id, label, label_idx, lesion_id, grup_id, diagnosis_confirm_type, dx_type, age, sex,
localization, dataset, yol` (`yol`, `data/isic2018/` köküne göre). `label_idx` sırası
MEL=0, NV=1, BCC=2, AKIEC=3, BKL=4, DF=5, VASC=6 (resmî GT sütun sırası).

**Gerekçe (V3/V4):** Resmî Validation yalnız 193 görüntüden oluşuyor. DF'de 1, VASC'ta 3, AKIEC'te 8 örnek
var. Bu kümede balanced accuracy, tek bir DF örneğinin doğru ya da yanlış sınıflanmasıyla ±1/7 ≈ 14 puan
oynar, yani model seçimi için çok gürültülü. Resmî Validation için lesion_id da yayımlanmamış. Bu yüzden
seçim kümesi olarak resmî Training'den lezyon-gruplu %15 ayrıldı (DF 17, VASC 21, AKIEC 49). Aynı lezyonun
birden çok görüntüsü var (aşağıda), dolayısıyla görüntü bazlı rastgele bölme val'i şişirirdi. Gruplu bölme
alan protokolünün gereği (`alan-protokolleri.md` §03: "Aynı hastadan birden çok görüntü → hasta bazlı bölme
(ISIC'te lezyon id kontrolü)"). Resmî test tek bir kez, K5'te, raporlanır (resmî metrik: balanced
accuracy + makro AUC).

## Dağılım

| sınıf | train (deney) | val (deney) | resmî Training toplam | resmî Validation | resmî Test |
|---|---:|---:|---:|---:|---:|
| MEL | 945 (11.1%) | 168 (11.2%) | 1113 (11.1%) | 21 (10.9%) | 171 (11.3%) |
| NV | 5699 (67.0%) | 1006 (66.9%) | 6705 (66.9%) | 123 (63.7%) | 909 (60.1%) |
| BCC | 436 (5.1%) | 78 (5.2%) | 514 (5.1%) | 15 (7.8%) | 93 (6.2%) |
| AKIEC | 278 (3.3%) | 49 (3.3%) | 327 (3.3%) | 8 (4.1%) | 43 (2.8%) |
| BKL | 934 (11.0%) | 165 (11.0%) | 1099 (11.0%) | 22 (11.4%) | 217 (14.4%) |
| DF | 98 (1.2%) | 17 (1.1%) | 115 (1.1%) | 1 (0.5%) | 44 (2.9%) |
| VASC | 121 (1.4%) | 21 (1.4%) | 142 (1.4%) | 3 (1.6%) | 35 (2.3%) |
| **toplam** | 8511 | 1504 | 10015 | 193 | 1512 |

Dengesizlik oranları (en çok / en az):
- train (deney): NV/DF = 58.15 (NV/VASC 47.1)
- val (deney): NV/DF = 59.18
- resmî Training: NV/DF = 58.30
- resmî Validation: NV/DF = 123.0
- resmî Test: NV/VASC = 25.97, NV/DF = 20.66

Test kümesi azınlık sınıflarında (DF, VASC, BKL, BCC) training'den daha zengin. Bu, dengeli loss
varyantlarının val (deney) ile test arasında farklı davranmasına yol açabilir; `deney-tahlilci`'ye not.

Lezyon bazında sınıf sayıları (resmî Training): MEL 614, NV 5403, BCC 327, AKIEC 228, BKL 727, DF 73, VASC 98.

Metadata (HAM10000, 10015 satır): yaş 0–85, 57 eksik. Konum 15 kategori. Kaynak dataset (Training):
vidir_molemax 3954, vidir_modern 3363, rosendahl 2259, vienna_dias 439. Kaynak dataset (Test, Dataverse,
yalnız sayım): vidir_molemax 495, vidir_modern 414, **external 316**, rosendahl 267, vienna_dias 19,
1 boş. Test'te training'de hiç bulunmayan bir "external" kaynak var, yani alan kayması mevcut.
Metadata eksikliği: train.csv'de age 48, val.csv'de age 9 eksik. resmi_val.csv'de metadata tamamen boş
(ISIC/Dataverse resmî val metadata'sı yayımlamamış). test.csv'de age 282, sex/localization/dataset 1 eksik.
Metadata füzyonu varyantı için not: resmî val'de metadata yok; o küme yalnız görüntü-tek modelle raporlanabilir.

## Sızıntı denetimi

**(a) Görüntü id çakışması (resmî bölümler):** train∩val = **0**, train∩test = **0**, val∩test = **0**.
Bayt düzeyinde aynı (SHA256) dosyalar: bölümler arası kopya grubu **0**. Training içinde 2 kopya grubu
var (4 görüntü): ISIC_0024366 = ISIC_0029861 (HAM_0002300) ve ISIC_0024777 = ISIC_0029938 (HAM_0001895).
Her ikisi de aynı lezyon içinde ve deney split'inde birlikte duruyor (ilki val'de, ikincisi train'de).

**(b) lesion_id gruplaması (resmî Training):**
- 10015 görüntü 7470 lezyona ait. lesion_id eksik: 0.
- Birden çok görüntüsü olan lezyon: **1956**. Bu lezyonlardaki görüntü: **4501** (%44.9).
- Tek görüntülü lezyon: 5514.
- Lezyon başına görüntü dağılımı: 1→5514, 2→1423, 3→490, 4→34, 5→5, 6→4.
- Etiketi tutarsız lezyon: 0.
- Test (Dataverse, yalnız sayım): 1512 görüntü, 1223 lezyon (HAMTEST_* id'leri). 226 lezyon birden çok
  görüntülü (515 görüntü). Training ile ortak lesion_id **0**; ad alanları ayrı olduğu için bu sayı sızıntı
  kanıtı sayılmaz, bu yüzden (c) yapıldı.
- **Deney split'inde:** train∩val lezyon = **0**, grup = **0** (betikte `assert` ile).

**(c) Yakın-kopya taraması (pHash + piksel doğrulaması):** `imagehash.phash` 64-bit kullanıldı. Bütün
çiftlerin Hamming mesafeleri hesaplandı (test×train 1512×10015, val×train, test×val, train içi). Çift sayıları:

| karşılaştırma | pHash ≤0 | ≤2 | ≤4 | ≤6 | ≤8 | ≤10 |
|---|---:|---:|---:|---:|---:|---:|
| resmî val × train | 1 | 3 | 9 | 55 | 171 | 615 |
| resmî test × train | 1 | 8 | 80 | 344 | 1438 | 4579 |
| resmî test × resmî val | 0 | 0 | 0 | 0 | 17 | 68 |
| train içi, aynı lezyon | 18 | 63 | 112 | 156 | 189 | 238 (toplam 3207 aynı-lezyon çifti) |
| train içi, farklı lezyon | 1 | 33 | 313 | 1534 | 5621 | 17503 |

Görsel kalibrasyonda (yalnız train ve resmî val görüntülerine bakıldı) pHash'in dermoskopide özgül olmadığı
görüldü. Vinyetli dairesel alan ve merkezde tek koyu leke düzeni, farklı lezyonlarda da pHash ≤2 ve
gri-NCC ≥0.98 üretiyor. Bu yüzden pHash yalnız aday üretmek için kullanıldı (pHash ≤10 olan 23 003 çift).
Karar iki aşamalı piksel ölçütüyle verildi (`scripts/yakin_kopya_dogrula.py`):
`ncc_flip` (96×72 gri, 8 yönelimin en büyüğü) ve `ncc_kenar`. `ncc_kenar`, ncc_flip ≥0.90 olan çiftlerde
200×150 gri gradyan büyüklüğü haritası üzerinde hesaplanan NCC'dir; kıl, doku ve kenar hizasını ölçer.

| karşılaştırma | ncc_flip ≥0.90 | ≥0.95 | ≥0.98 | ncc_kenar ≥0.5 | ≥0.7 | ≥0.85 | ncc_kenar max |
|---|---:|---:|---:|---:|---:|---:|---:|
| resmî val × train | 30 | 3 | 0 | 2 | 0 | **0** | 0.551 |
| resmî test × train | 388 | 31 | 0 | 63 | 0 | **0** | 0.628 |
| resmî test × resmî val | 6 | 0 | 0 | 1 | 0 | **0** | 0.504 |
| train içi, aynı lezyon | 171 | 141 | 99 | 98 | 45 | — | 1.000 |
| train içi, farklı lezyon | 1441 | 119 | 5 | 228 | 4 | **1** | 0.896 |

Eşik kalibrasyonu (görsel, yalnız train/val): farklı lesion_id'li 12 train çifti ve en yüksek NCC'li 3 resmî-val×train çifti tek tek
incelendi. ncc_kenar = 0.759, 0.735 ve 0.731 olan çiftlerin farklı lezyonlar olduğu görüldü. ncc_kenar = 0.896
olan çift **aynı çekim** (renk kaymalı kopya) çıktı. **Eşik: ncc_kenar ≥ 0.85 = doğrulanmış yakın-kopya.**
Sonuçlar:
- **resmî val × train: 0**, **resmî test × train: 0**, **test × val: 0** doğrulanmış yakın-kopya.
  Bölümler arası en yüksek ncc_kenar 0.628 (test×train), farklı lezyon olduğu görsel olarak doğrulanmış
  train çiftlerinin değerlerinin (≥0.73) altında. Test görüntüleri **gözle açılmadı** (kilit kuralı);
  test için karar yalnız sayısal ölçüte dayanıyor.
- **Training içinde 1 doğrulanmış kopya, farklı lesion_id ile:** ISIC_0025226 (HAM_0004919) ve
  ISIC_0030074 (HAM_0000140). pHash 2, ncc_flip 0.998, ncc_kenar 0.896. Metadata da aynı (40, male,
  upper extremity, vienna_dias, histo). **Önlem:** `split_olustur.py` içindeki `GRUP_BIRLESTIR` ile iki
  lezyon aynı gruba zorlandı (`grup_id`). İki görüntü de deney-val'de duruyor.
- **Deney train × deney val:** lesion_id ortak 0, grup ortak 0, SHA256 ortak 0. Aday çift (pHash ≤10)
  4404, bunların ncc_kenar ≥0.85 olanı **0**. En yüksek ncc_kenar 0.735 ve bu, görsel olarak farklı lezyon
  olduğu doğrulanmış çift.

Bölme türü: resmî train/val/test (challenge tanımı) ve resmî Training içinde lezyon-gruplu iç val.
Normalizasyon istatistikleri (ör. kanal ortalaması) hesaplanacaksa yalnız `train.csv` görüntülerinden
hesaplanmalı (ya da ImageNet istatistikleri kullanılmalı).

## Lisans ve etik

- **Lisans: CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International). CC-0 **değil**.
  Üç bağımsız kaynakla doğrulandı: (1) challenge.isic-archive.com/data sayfasında 2018 verisi için
  "CC-BY-NC" yazıyor ve by-nc/4.0 bağlantısı veriliyor; (2) zip'lerin içindeki `LICENSE.txt`
  ("Attribution-NonCommercial 4.0 International") ve `ATTRIBUTION.txt` ("…(c) by ViDIR Group, Department of
  Dermatology, Medical University of Vienna … licensed under a Creative Commons Attribution-NonCommercial 4.0
  International License"); (3) Harvard Dataverse HAM10000 termsOfUse: CC BY-NC 4.0.
- **Ticari kısıt:** Ticari kullanım yasak. Akademik yayın serbest. Veri yeniden dağıtılmaz; Colab aynı resmî
  URL'lerden indirir.
- **Atıf gereği** (site: "to comply with the CC-BY-NC license … must be cited as"):
  Tschandl P., Rosendahl C., Kittler H. "The HAM10000 dataset, a large collection of multi-source
  dermatoscopic images of common pigmented skin lesions." *Sci. Data* 5, 180161 (2018),
  doi:10.1038/sdata.2018.161; ve Codella N. et al. "Skin Lesion Analysis Toward Melanoma Detection 2018:
  A Challenge Hosted by the International Skin Imaging Collaboration (ISIC)." arXiv:1902.03368 (2019).
- **Klinik iddia yok:** Bu çalışmadaki modeller ve sonuçlar yalnız yöntemsel karşılaştırma içindir.
  Tanısal ya da klinik kullanım, doğruluk veya güvenlik iddiası yapılmaz (V6, `alan-protokolleri.md` §03).
- **Kişisel veri:** Görüntüler kaynakta anonimleştirilmiş. Metadata yalnız yaklaşık yaş (5'lik), cinsiyet
  ve konum içeriyor. Kimliklendirmeye yönelik bir işlem yapılmaz.

## Literatürle uyum

| büyüklük | ölçülen | literatür/resmî | durum |
|---|---:|---:|---|
| Training görüntü | 10015 | 10015 (ISIC site; Tschandl 2018 Tablo 1) | ✓ |
| Test görüntü | 1512 | 1512 (ISIC site: "1512 images") | ✓ |
| Validation görüntü | 193 | site sayı vermiyor | ölçülen değer raporlanır |
| Training sınıf sayıları | MEL 1113, NV 6705, BCC 514, AKIEC 327, BKL 1099, DF 115, VASC 142 | Tschandl 2018 Tablo 1 (HAM10000): aynı | ✓ birebir |
| Training lezyon sayısı | 7470 | makale metni benzersiz lezyon sayısını vermiyor ("number of images … does not correspond to the number of unique lesions") | ölçülen değer raporlanır |
| LesionGroupings satırı | 10015 | site: "10015 entries" | ✓ |
| Zip boyutları | 2.58 GiB / 50.8 MiB / 401 MiB | site: 2.6GB / 51MB / 401MB | ✓ |
| Çözünürlük | 600×450 (hepsi) | HAM10000: 600×450 | ✓ |

`konu.md` "~10k görüntü, birkaç GB, ISIC Archive (CC)" ile uyumlu. Lisans "CC" yerine **CC BY-NC 4.0**
olarak kesinleştirildi. `literatur-cipa.md` henüz yazılmadığı için (K1.5 paralel) onunla karşılaştırma
yapılmadı.

## Belirsizlikler

1. **Yakın-kopya denetiminin kapsamı:** Adaylar pHash ≤10 ile üretildi. pHash dönme, ayna ve ölçek
   değişimine duyarlı olduğu için döndürülmüş, kırpılmış ya da farklı büyütmeyle çekilmiş aynı lezyon
   (HAM10000'de yaygın) bu taramada yakalanmaz. Denetim "aynı çekimin kopyası"nı hedefliyor. Training içinde
   bu tür aynı-lezyon çekimleri lesion_id gruplamasıyla korunuyor. Test için lesion_id ad alanı ayrı
   olduğundan, farklı açıdan çekilmiş aynı lezyonun hem training'de hem test'te bulunma olasılığı bu
   denetimle dışlanamaz. Bu, resmî challenge split'inin bir özelliği ve bütün ISIC 2018 sonuçları için
   ortak bir sınırlama.
2. **ncc_kenar eşiği (0.85)** 12 train ve 3 val×train çiftinin görsel incelemesiyle seçildi. Bölümler arası en
   yüksek değer (0.628) eşiğin çok altında, dolayısıyla sonuç eşik seçimine duyarlı değil (0.7'de de 0).
3. **Resmî val metadata'sı yok.** Metadata füzyonu varyantı resmi_val'de değerlendirilemez. İkincil rapor
   yalnız görüntü-tek modellerle verilir ya da metadata eksik kabul edilir.
4. **Test dağılım kayması:** "external" kaynak (316 görüntü) ve farklı sınıf oranları var. Val (deney)
   skoru test skorunu iyimser tahmin edebilir. Kilitli test bu yüzden ayrıca raporlanır.
5. **Ortam notu:** Windows Uygulama Denetimi pandas 3.1.2 ve PyWavelets `_cwt` DLL'lerini engelledi.
   pandas 2.3.3'e sabitlendi (`env/KURULUM.md`). Sonuçları etkilemiyor; Colab'da bu kısıt yok.
6. **İndirme hızı:** ISIC S3 bağlantı başına yaklaşık 0.13 MiB/s veriyordu. `--baglanti 16` paralel Range
   indirmesi kullanıldı ve aradaki DNS kesintisinden sonra kaldığı yerden devam etti. Colab'da da aynı
   betik kullanılır; indirme süresi değişkendir.
7. `data/denetim/goruntu_listesi.csv` test görüntülerinin hash ve çözünürlük istatistiklerini içerir.
   Etiket içermez, ama eğitim kodu bu dosyayı okumamalı.
