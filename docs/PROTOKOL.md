# Deney protokolü

Bu belge, sonuçların sonradan ayarlanmasını önlemek için uygulanan kuralları ve bunların repodaki kayıtlarını özetler. Bağlayıcı metinler `deney/` altındaki özgün dosyalardır; bu belge yalnız bir yol haritasıdır.

## 1. Rakip ve replikasyon kapısı

- **Rakip:** Karabiyik ve ark. (2026) Tablo 4 eğitim düzeni. ImageNet ön-eğitimli EfficientNet-B0 (`timm 1.0.31`, `efficientnet_b0.ra_in1k`), düz CE, Adam (10⁻⁴), yığın boyu 32, 20 epoch, 224×224 girdi.
- **Kurulum:** timm sabit commit'te (`43b549b`), kütüphane koduna yama yapılmadan. Bkz. [`deney/rakip/KURULUM.md`](../deney/rakip/KURULUM.md) ve [`YAMALAR.md`](../deney/rakip/YAMALAR.md).
- **Replikasyon kapısı:** İç doğrulama BAcc'ı 0.696 ± 0.007 (3 tohum); literatür aralığı 0.66–0.76 içinde, kapı YEŞİL. Kayıt: [`deney/sonuclar/replikasyon.md`](../deney/sonuclar/replikasyon.md).
- **Rakipten sapmalar:** Beş uygulama farkı ve gerekçeleri makalenin Deneysel Kurulum bölümündedir.

## 2. Ön-kayıtlı, tek-değişkenli hipotez döngüsü

Her müdahale bir **hipotez kartıdır** ([`deney/hipotezler/H01.md`](../deney/hipotezler) … `H10.md`). Kartlar koşumdan önce yazıldı ve sonradan değiştirilmedi; düzeltme gerekirse yeni kart açıldı. Her kartta şunlar bulunur: ebeveyn, değişen tek faktör, beklenen kazanç aralığı ve kaynağı, bütçe ve karar eşikleri.

| Karar | Kural (iç doğrulama, ebeveyne göre) |
|---|---|
| **TUT** | Δ_b ≥ +1.0 ve Δ₅ ≥ +1.0 puan, tohumların ≥ 2/3'ünde Δ_b > 0, İNCELE tetiklenmemiş |
| **ÖLDÜR** | Δ_b ≤ +0.5 ya da Δ₅ ≤ 0 (ayrıca makro AUC çöküşü ya da süre kapısı aşımı) |
| **İNCELE** | Literatür-çıpalı kazanç tavanı ya da mutlak doğrulama BAcc'ı 0.84 aşılırsa; sızıntı kontrol listesi uygulanır |
| **UZAT** | Ara bant: tohum 3 ve 4 eklenir |

Δ_b en iyi epoch'taki, Δ₅ son beş epoch ortalamasındaki farktır. Eşikler hiçbir turda gevşetilmedi.

**Koşum disiplini:** Her tur üç aşamada yürütüldü: duman (tek tohum, 2 epoch), ön-uçuş (3 epoch), tam protokol (tohum 0–2). Her aşamanın beklentisi koşumdan önce [`deney/kuyruk/*.beklenti.json`](../deney/kuyruk) dosyasına yazıldı. `tools/kosum.py` her koşuma yapılandırma, ortam ve sonuç damgası (`.done`) basar.

**Başarısız denemeler:** Öldürülen ve askıya alınan kartlar (H02–H04, H06–H08, H08b, H10) gerekçeleriyle makalenin "Başarısız denemelerin analizi" bölümünde ve [`deney/hipotezler/SIRALAMA.md`](../deney/hipotezler/SIRALAMA.md) içinde raporlanmıştır.

## 3. Tek açılışlı test kilidi

- **Protokol:** [`deney/sonuclar/k5-protokol.md`](../deney/sonuclar/k5-protokol.md), test açılmadan önce yazıldı ve SHA256 özetiyle kayda geçti.
- **Kollar ve ağırlıklar:** Test kolları ve kullanılacak ağırlıklar iç doğrulamada donduruldu. SHA256 listesi: [`k5-test-ckpt-listesi.csv`](../deney/sonuclar/k5-test-ckpt-listesi.csv).
- **Açılış:** Resmî test kümesi `2026-12-04T07:25:30Z` tarihinde **bir kez** açıldı ([`k5t-kilit-acilis.json`](../deney/sonuclar/k5t-kilit-acilis.json)). Bundan önceki bir deneme, satır sonu (CRLF) hatası nedeniyle test verisine erişmeden düştü; açılış sayılmaz.
- **Birincil kıyaslar (Holm, m = 2):** P1 = K − B384 (görüntü-tek, aynı önbellek); P2 = H09@K − B384-meta (metadata'lı).
- **İstatistik:** Tohum-eşleştirilmiş BAcc farkı; görüntü düzeyinde eşleştirilmiş, sınıf-tabakalı bootstrap (B = 10 000, `numpy.random.default_rng(20261203)`).
- **Geçme ölçütü:** Holm-düzeltilmiş GA alt sınırı > 0, Δ ≥ +1.0 puan ve kırmızı bayrak yok.
- **Kırmızı bayraklar (R1–R6):**
  - R1: boru hattı yeniden üretimi.
  - R2: ağırlık SHA256 uyuşmazlığı.
  - R3: test.csv SHA256 uyuşmazlığı ya da n ≠ 1 512.
  - R4: herhangi bir tek modelin test BAcc'ı 0.885 tavanını aşıyor.
  - R5: test kazancı, iç doğrulama kazancını 4 puandan fazla aşıyor.
  - R6: test anahtarı hijyeni.
  - Test açılışında hiçbiri tetiklenmedi.

### Sapma kaydı

**SAPMA-1 (test öncesi):** R1 boru hattı kontrolü, `cudnn.benchmark` çalıştırmalar arasında belirlenimsiz olduğu için tutmadı. Test açılmadan önce, protokol gereği kullanıcı kararıyla belirlenimci cuDNN yoluna geçildi. R1 ölçütü de fp16 eşitlik çevirmelerine göre yeniden tanımlandı. Kayıt: `k5-protokol.md` §SAPMA-1. Bu yeni ölçüt test öncesinde geçti.

**Beklenti ihlali:** k5a aşama-2'de beklenti tavanı aşıldı. Eşik gevşetilmedi; mekanik açıklama [`beklenti-ihlali-k5a.md`](../deney/sonuclar/beklenti-ihlali-k5a.md) dosyasında.

## 4. Test sonrası keşif analizleri

Eğitimsiz logit ayarı (pLA) kıyasları, τ taraması, sınıf kırılımı ve test-anı metadata maskelemesi **test açıldıktan sonra** eklendi. Bunlar makalede ve bu repoda **ön-kayıtsız keşif** olarak etiketlidir. Betikler: `deney/scripts/makale_*.py`.

## 5. Belgelerdeki rol adları

Ön-kayıt ve kuyruk belgelerinde geçen rol adları (ör. "şef", "deney-yürütücü", "deney-tahlilci"), deney sürecindeki görev ayrımını gösterir: kart yazımı, koşum yürütme ve sonuç tahlili. Bu belgeler zaman damgalı ön-kayıt niteliği taşıdığından, bütünlükleri korunmak üzere değiştirilmeden yayımlanmıştır.
