<div align="center">

# ISIC 2018'de Dengeli Doğruluk Kazancının Ayrıştırılması

**Eğitim-zamanı ve eğitimsiz logit ayarının eşleştirilmiş karşılaştırması**

[![CI](https://github.com/esmapasaoglu/isic2018-logit-adjustment/actions/workflows/ci.yml/badge.svg)](https://github.com/esmapasaoglu/isic2018-logit-adjustment/actions/workflows/ci.yml)
[![Makale PDF](https://img.shields.io/badge/makale-PDF-b31b1b.svg)](paper/main.pdf)
[![Ağırlıklar](https://img.shields.io/badge/a%C4%9F%C4%B1rl%C4%B1klar-v1.0.0-0054a6.svg)](https://github.com/esmapasaoglu/isic2018-logit-adjustment/releases/tag/v1.0.0)
[![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-737373.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-0054a6.svg)](requirements.txt)

[Esmanur Paşaoğlu](https://orcid.org/0009-0003-4251-3576) · [İlker Yoncacı](https://orcid.org/0009-0005-4263-9632)<br>
OSTİM Teknik Üniversitesi

</div>

<p align="center">
  <img src="assets/fig_hero.png" alt="Ana bulgu: eğitimli logit-ayarlı kayıp B384'e göre +7.53 puan kazandırır; aynı ofseti yeniden eğitim olmadan uygulamak +6.99 puan, yani kazancın %92.8'ini verir; eğitimli kaybın ek katkısı +0.54 puan ve güven aralığı sıfırı kapsar." width="840">
</p>

> **Tek cümlede:** Dermoskopide sınıf dengesizliği için eğitilen logit-ayarlı kayıp, dengeli doğruluğu **+7.53 puan** artırır. Aynı düzeltmeyi **yeniden eğitim yapmadan**, hazır modelin çıktısına uygulamak bu kazancın **%92.8'ini** verir. Geriye kalan **+0.54 puan** istatistiksel olarak sıfırdan ayrılamaz.

Bildirilen dengesizlik kazançlarının büyük kısmı daha iyi öğrenilmiş temsillerden değil, **karar eşiğinin kaymasından** geliyor olabilir. Bu repo, bunu sınayan çalışmanın bütün kodunu, ön-kayıtlarını, koşum kayıtlarını, test tahminlerini, model ağırlıklarını ve makaleyi içerir.

<details>
<summary><b>English summary</b></summary>

We decompose the balanced-accuracy gain of a class-imbalance remedy on ISIC 2018 Task 3. Against a replicated EfficientNet-B0 baseline, a configuration trained with the logit-adjusted loss (selected on internal validation by a pre-registered, one-variable-at-a-time loop) improves test balanced accuracy by **+7.53 points** [95% CI +5.27, +9.89] over a cache-matched baseline. Applying the same class-prior offset **post hoc, without retraining**, reproduces **92.8%** of that gain; the remaining difference (+0.54 [−1.32, +2.37]) is indistinguishable from zero. The official test set was opened exactly once. The manuscript is in Turkish ([`paper/main.pdf`](paper/main.pdf)).
</details>

---

## İçindekiler

- [Temel bulgular](#temel-bulgular)
- [Hızlı başlangıç](#hızlı-başlangıç)
- [Repo yapısı](#repo-yapısı)
- [Tekrar üretilebilirlik ve protokol](#tekrar-üretilebilirlik-ve-protokol)
- [Veri](#veri)
- [Model ağırlıkları](#model-ağırlıkları)
- [Atıf](#atıf)
- [Lisans](#lisans)

## Temel bulgular

ISIC 2018 Task 3 resmî test kümesi (1 512 görüntü, **bir kez açıldı**), EfficientNet-B0, üç tohum. Değerler dengeli doğruluk (BAcc) farkıdır (puan); köşeli parantezde %95 sınıf-tabakalı bootstrap güven aralığı verilmiştir (B = 10 000).

| Karşılaştırma | Fark | %95 GA | Statü |
|---|---:|:---:|---|
| **K − B384** · eğitimli LA, aynı önbellekli rakibe göre | **+7.53** | [+5.27, +9.89] | birincil (Holm *m* = 2) |
| **H09@K − B384-meta** · metadata'lı aile | **+6.31** | [+3.95, +8.77] | birincil (Holm *m* = 2) |
| (B384 + pLA) − B384 · eğitimsiz önsel düzeltmesi | +6.99 | [+5.19, +8.97] | keşif |
| K − (B384 + pLA) · eğitimli LA'nın ek katkısı | +0.54 | [−1.32, +2.37] | keşif |
| H09@K − (B384-meta + pLA) | +0.69 | [−1.15, +2.52] | keşif |

- Eğitimsiz düzeltme (pLA), eğitimli LA kazancının **%92.8'ini** yeniden üretir.
- Test anında tüm metadata maskelendiğinde H09@K'nin K'ye göre kazancının **%72.4'ü** korunur. Bu yüzden metadata bilgisinin etkisi, dal eğitiminin etkisinden ayrışmaz.
- pLA kıyasları ön-kayıtsız keşiftir. Sonuçlar klinik bir iddia taşımaz.

<table>
<tr>
<td width="50%"><img src="assets/fig_forest.png" alt="Forest grafiği: birincil, ikincil ve keşif karşılaştırmalarının test BAcc farkları ve güven aralıkları"></td>
<td width="50%"><img src="assets/fig_ladder.png" alt="Merdiven grafiği: her kol ailesinde eğitimli LA, eğitimsiz LA uygulanmış CE kolunun yayılımı içinde"></td>
</tr>
<tr>
<td><b>Karşılaştırmalar.</b> Birincil farklar (mavi) sıfırı kesmez. Eğitimsiz LA'lı rakibe karşı farklar (turuncu) ise sıfırı kapsar.</td>
<td><b>Kol başına test BAcc.</b> Üç kol ailesinin hepsinde eğitimli LA (mavi), eğitimsiz LA uygulanmış CE kolunun (turuncu) ±1 SD aralığındadır.</td>
</tr>
</table>

Renkler tüm grafiklerde aynı anlamı taşır: **mavi** eğitimli logit-ayarlı kayıp, **turuncu** eğitimsiz (post-hoc) logit ayarı, **gri** düz çapraz entropi.

## Hızlı başlangıç

Üç düzey var. Her biri bir öncekinden daha fazla kaynak ister.

### 1 · Test istatistiklerini kayıtlı tahminlerden yeniden hesapla (CPU, ~1 dk, veri gerekmez)

```bash
git clone https://github.com/esmapasaoglu/isic2018-logit-adjustment.git
cd isic2018-logit-adjustment/deney
pip install numpy pandas scipy scikit-learn
python scripts/k5_test_analiz.py --mod test --cikti /tmp/k5-test
python ../tools/sonuc_dogrula.py --beklenen sonuclar/k5-test --uretilen /tmp/k5-test
```

Bu adım makaledeki bütün birincil ve ikincil test sayılarını (P1, P2, güven aralıkları, Holm sınırları, kol özetleri) 30 test koşumunun kayıtlı tahminlerinden yeniden üretir. Kayıtlı sonuçlarla karşılaştırmayı da yapar; GitHub Actions bunu her push'ta tekrarlar.

### 2 · Makaleyi derle

```bash
cd paper
tectonic --keep-logs main.tex        # ya da: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### 3 · Tam yeniden eğitim (GPU)

Veri indirme, bölmeler, önbellek, rakip replikasyonu, hipotez turları ve tek açılışlı test için adım adım kılavuz: **[docs/TEKRAR-URETIM.md](docs/TEKRAR-URETIM.md)**. Tüm koşumlar Google Colab'da tek bir Tesla T4 ile yapıldı (toplam ≈ 35 GPU-saat).

## Repo yapısı

```
isic2018-logit-adjustment/
├── paper/                 Makale: main.tex, main.pdf, references.bib, figures/ (pgfplots), evidence/evidence.json
├── deney/                 Deney çalışma alanı (tüm komutlar buradan çalışır)
│   ├── scripts/           Veri, eğitim, test ve analiz betikleri
│   ├── varyantlar/        Her hipotez kolunun eğitim kodu (rakip koduna dokunmadan)
│   ├── hipotezler/        Ön-kayıtlı hipotez kartları (H01–H10) ve sıralama
│   ├── kuyruk/            Koşum kuyrukları (.jsonl) ve ön-kayıtlı beklentiler (.beklenti.json)
│   ├── runs/              143 koşumun yapılandırması, metrikleri ve tahminleri (ağırlıklar Release'te)
│   ├── sonuclar/          Leaderboard, test analizi, ablasyon, K5 protokolü ve karar kaydı
│   ├── data/              Veri manifesti, SHA256'lar, lezyon-gruplu bölmeler, sızıntı denetimi
│   ├── rakip/             Rakip kurulumu (timm, sabit commit; alt modül)
│   ├── env/               Ortam kilitleri (yerel ve Colab)
│   ├── colab/             Colab başlatma betikleri ve defter
│   └── gunluk/            Deney günlüğü (arızalar, VM kayıpları, bütçe)
├── tools/                 Koşum sarmalayıcısı, kuyruk yöneticisi, beklenti/replikasyon kapıları, sonuç doğrulayıcı
├── docs/                  Tekrar üretim kılavuzu, protokol ve veri belgeleri
├── assets/                README görselleri (PDF, SVG, 300 DPI PNG) ve üretim betiği
└── .github/               CI (kod, sonuç yeniden üretimi, makale derleme) ve issue şablonları
```

Dosya ve klasör adları deneyin yürütüldüğü hâliyle korunmuştur. Kuyruk dosyaları ve koşum damgaları bu yollara başvurur.

## Tekrar üretilebilirlik ve protokol

Çalışma, sonuçların sonradan ayarlanmasını önleyecek biçimde tasarlandı. Ayrıntılar **[docs/PROTOKOL.md](docs/PROTOKOL.md)** belgesinde.

- **Ön-kayıt:** Her hipotez kartı koşumdan önce yazıldı (beklenen etki, karar eşikleri, öldürme kuralı) ve sonradan değiştirilmedi. Başarısız ve askıdaki kartlar da raporlandı.
- **Test kilidi:** Resmî test kümesi yalnız bir kez açıldı (`2026-12-04T07:25:30Z`, [`deney/sonuclar/k5t-kilit-acilis.json`](deney/sonuclar)). Kıyaslar ve geçme ölçütü açılıştan önce [`deney/sonuclar/k5-protokol.md`](deney/sonuclar/k5-protokol.md) içinde sabitlendi.
- **Sapma kaydı:** Test öncesindeki tek protokol değişikliği (SAPMA-1, belirlenimci cuDNN yolu) gerekçesiyle kayıtlıdır.
- **İzlenebilirlik:** Makaledeki her sayı [`paper/evidence/evidence.json`](paper/evidence/evidence.json) içinde kaynağına bağlıdır.

## Veri

[ISIC 2018 Task 3](https://challenge.isic-archive.com/data/#2018) (HAM10000 tabanlı, 7 sınıf) kullanıldı. Veri **yeniden dağıtılmaz** (CC BY-NC); `deney/scripts/veri_indir.py` resmî kaynaklardan indirir ve sabitlenmiş SHA256 özetleriyle doğrular. Bölmeler (lezyon-gruplu, tohum 42) repodadır. Ayrıntılar: **[docs/VERI.md](docs/VERI.md)**.

## Model ağırlıkları

Test edilen 8 kolun 30 ağırlığı (her biri 16.3 MB) [**v1.0.0 Release**](https://github.com/esmapasaoglu/isic2018-logit-adjustment/releases/tag/v1.0.0) ekindedir. Her dosyanın SHA256 özeti, test açılışından önce kaydedilen [`deney/sonuclar/k5-test-ckpt-listesi.csv`](deney/sonuclar/k5-test-ckpt-listesi.csv) ile eşleşir.

| Kol | Açıklama | Tohum |
|---|---|:---:|
| `baseline256` | Rakip protokol (düz CE, 256 önbellek) | 0–2 |
| `B384` | Rakip + 384 önbellek (adil rakip) | 0–2 |
| `H01` | Logit-ayarlı kayıp, 256 önbellek | 0–4 |
| `H05` | Logit-ayarlı kayıp, 384 girdi | 0–4 |
| `K` | Seçilen yapılandırma: logit-ayarlı kayıp, 384 önbellek, 224 girdi | 0–4 |
| `B384-meta` | B384 + metadata dalı | 0–2 |
| `H09@K` | K + metadata dalı | 0–2 |
| `H09-384` | Metadata, 384 girdi (ikincil, keşif) | 0–2 |

## Atıf

Makale değerlendirme aşamasındadır. Atıf bilgisi [`CITATION.cff`](CITATION.cff) dosyasındadır (GitHub'da "Cite this repository").

```bibtex
@article{pasaoglu2026isic,
  title  = {ISIC 2018'de Dengeli Doğruluk Kazancının Ayrıştırılması: Eğitim-Zamanı ve Eğitimsiz Logit Ayarının Eşleştirilmiş Karşılaştırması},
  author = {Paşaoğlu, Esmanur and Yoncacı, İlker},
  year   = {2026},
  note   = {Değerlendirmede. Kod: https://github.com/esmapasaoglu/isic2018-logit-adjustment}
}
```

## Lisans

- **Kod** (`deney/`, `tools/`, `assets/*.py`): [MIT](LICENSE).
- **Makale metni ve şekiller** (`paper/`, `assets/`): tüm hakları yazarlara aittir. Dergi yayımından sonra yayıncının lisansına göre güncellenecektir.
- **Veri:** ISIC 2018 / HAM10000, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Bu repo veriyi içermez.
- **Rakip kodu:** [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0), alt modül olarak sabit commit'te; değiştirilmedi.
