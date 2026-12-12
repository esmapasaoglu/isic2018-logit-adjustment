# Hata Analizi — baseline (K3.5, deney-tahlilci mod 1)

*2026-12-01 · Konu 3.4 ISIC 2018 T3 · rakip: timm 1.0.31 `efficientnet_b0.ra_in1k`, 224 px, düz CE, Adam lr 1e-4 sabit, b32, 20 epoch (Colab T4)*

**Girdi koşumları (n=3):** `runs/20261201-133702_baseline_s0`, `runs/20261201-135513_baseline_s1`, `runs/20261201-141326_baseline_s2`
(`val_pred.csv` = en iyi val-BAcc epoch'unun tahminleri; `gecmis.csv`; `metrics.json`). Veri: `data/splits/train.csv` (önsel/frekans), `data/splits/val.csv` (metadata).
**Yeniden üretim:** `python scripts/hata_kirilim.py --varyant baseline --cikti sonuclar/hata-kirilim.csv` (WS kökünden; K5'te kazanan varyant için `--varyant <ad>`).
Tüm sayılar `sonuclar/hata-kirilim.csv` dosyasındandır. Biçim: ort ± std (ddof=1, n=3 seed).
**Test kilidi:** `data/splits/test.csv` ve `data/denetim/goruntu_listesi.csv` açılmadı/okunmadı.

**Bütünlük kontrolleri (S grubu):** üç seed'de `argmax(p) == tahmin_idx` oranı 1.000. `val_pred.csv`'den yeniden hesaplanan BAcc,
`metrics.json`'daki değerle 6 basamakta aynı (0.692891 / 0.691383 / 0.704006). ECE (15 kutu) `metrics.json` ile aynı (0.0886 ± 0.0064).
Val etiketleri `val.csv` ile 1504/1504 eşleşiyor. Tahmin dosyaları güvenilir.

| genel | değer |
|---|---|
| val BAcc | **0.6961 ± 0.0069** |
| val acc | 0.8347 ± 0.0112 |
| makro AUC | 0.9621 ± 0.0017 |
| NLL | 0.6015 ± 0.0161 |
| ECE (15 kutu, maks. olasılık) | 0.0886 ± 0.0064 |
| ortalama maks. güven | 0.9198 ± 0.0072 (acc 0.8347'ye karşı → **+8.5 puan aşırı güven**) |

---

## 1. Sınıf başına başarım ve karışıklık

| sınıf | destek (val) | recall | precision | F1 | AUC (OvR) | BAcc kaybı (puan) = (1−recall)/7 |
|---|---:|---:|---:|---:|---:|---:|
| MEL | 168 | 0.556 ± 0.033 | 0.634 ± 0.069 | 0.590 ± 0.031 | **0.912** ± 0.008 | 6.35 ± 0.47 |
| NV | 1006 | 0.940 ± 0.015 | 0.895 ± 0.005 | 0.917 ± 0.005 | 0.950 ± 0.003 | 0.85 ± 0.21 |
| BCC | 78 | 0.671 ± 0.065 | 0.832 ± 0.053 | 0.740 ± 0.020 | 0.984 ± 0.004 | 4.70 ± 0.92 |
| AKIEC | 49 | 0.714 ± 0.054 | 0.664 ± 0.028 | 0.688 ± 0.039 | 0.988 ± 0.003 | 4.08 ± 0.77 |
| BKL | 165 | 0.616 ± 0.051 | 0.715 ± 0.028 | 0.661 ± 0.032 | 0.942 ± 0.005 | 5.48 ± 0.72 |
| DF | 17 | **0.471** ± 0.059 | 0.495 ± 0.071 | 0.481 ± 0.056 | 0.961 ± 0.016 | **7.56** ± 0.84 |
| VASC | 21 | 0.905 ± 0.000 | 0.814 ± 0.119 | 0.854 ± 0.064 | 0.999 ± 0.001 | 1.36 ± 0.00 |
| **toplam kayıp** | | | | | | **30.39** (= 1 − 0.6961) |

**BAcc'ı en çok aşağı çeken sınıflar:** DF (7.6 puan), MEL (6.3), BKL (5.5), BCC (4.7), AKIEC (4.1). Bu beş sınıf kaybın %92'si.
VASC ve NV toplam 2.2 puan.

**Karışıklık matrisi (seed ortalaması, sayım; satır = gerçek, sütun = tahmin):**

| gerçek \ tahmin | MEL | NV | BCC | AKIEC | BKL | DF | VASC |
|---|---:|---:|---:|---:|---:|---:|---:|
| MEL | **93.3** | 54.7 | 1.0 | 2.3 | 11.7 | 2.0 | 3.0 |
| NV | 35.3 | **946.0** | 3.7 | 1.7 | 15.7 | 2.7 | 1.0 |
| BCC | 2.3 | 13.0 | **52.3** | 4.0 | 4.0 | 1.7 | 0.7 |
| AKIEC | 2.3 | 1.3 | 0.7 | **35.0** | 8.3 | 1.3 | 0.0 |
| BKL | 15.0 | 35.3 | 5.3 | 7.0 | **101.7** | 0.7 | 0.0 |
| DF | 0.3 | 4.7 | 0.3 | 2.7 | 1.0 | **8.0** | 0.0 |
| VASC | 0.0 | 2.0 | 0.0 | 0.0 | 0.0 | 0.0 | **19.0** |

Satır-normalize (gerçek sınıfın yüzdesi): MEL→NV **%32.5**, DF→NV **%27.5**, BKL→NV **%21.4**, AKIEC→BKL %17.0, BCC→NV %16.7,
DF→AKIEC %15.7, VASC→NV %9.5, BKL→MEL %9.1, MEL→BKL %6.9.

**En sık karışma çiftleri (iki yön toplamı, ort. görüntü / seed; toplam hata 248.7):**
MEL↔NV **90.0** (MEL→NV 54.7 ± 3.8; NV→MEL 35.3 ± 13.1) · BKL↔NV 51.0 · BKL↔MEL 26.7 · BCC↔NV 16.7 · AKIEC↔BKL 15.3 ·
BCC↔BKL 9.3 · DF↔NV 7.3 · AKIEC↔BCC **4.7** (beklenen AKIEC↔BCC karışıklığı küçük; AKIEC'in asıl karışığı BKL).

**"NV çekimi" (BAcc kaybının hedef sütuna göre ayrışması, Σ_c CM[c,j]/n_c/7):** →NV **15.76 ± 0.99 puan** (toplam 30.39 puanın **%52'si**),
→BKL 5.22 ± 1.20, →AKIEC 3.80 ± 0.27, →MEL 3.19 ± 1.40, →BCC 1.07, →DF 0.96, →VASC 0.39.
Yani azınlık sınıflarının NV'ye kaçırılması tek başına BAcc kaybının yarısını açıklıyor.

## 2. Sınıf frekansı ↔ recall (dengesizlik etkisinin nicel kanıtı)

| sınıf | train n (%) | val recall | AUC | tahmin oranı | gerçek oran (val) |
|---|---:|---:|---:|---:|---:|
| NV | 5699 (67.0) | 0.940 | 0.950 | 0.703 ± 0.014 | 0.669 |
| MEL | 945 (11.1) | 0.556 | 0.912 | 0.099 ± 0.015 | 0.112 |
| BKL | 934 (11.0) | 0.616 | 0.942 | 0.095 ± 0.008 | 0.110 |
| BCC | 436 (5.1) | 0.671 | 0.984 | 0.042 ± 0.007 | 0.052 |
| AKIEC | 278 (3.3) | 0.714 | 0.988 | 0.035 ± 0.001 | 0.033 |
| VASC | 121 (1.4) | 0.905 | 0.999 | 0.016 ± 0.002 | 0.014 |
| DF | 98 (1.2) | 0.471 | 0.961 | 0.011 ± 0.002 | 0.011 |

- Spearman ρ(log n_train, recall) = **0.31 ± 0.02** (Pearson r = 0.35 ± 0.02), n=7 sınıf → **zayıf**. Dengesizlik recall'u tek başına
  açıklamıyor: VASC (%1.4) 0.905 recall'la ikinci en iyi; MEL/BKL (%11) DF'den sonra en kötü.
- Spearman ρ(log n_train, AUC) = **−0.60 ± 0.11**: azınlık sınıfları sıralama (AUC) açısından **daha iyi** ayrışıyor (BCC 0.984, AKIEC 0.988,
  VASC 0.999, DF 0.961), ama argmax kararında NV'ye kaybediliyor. Bu iki ayrı mekanizma demek:
  - **Karar eşiği/önsel sorunu** (yüksek AUC, düşük recall): DF (AUC 0.961 / recall 0.471), BCC (0.984 / 0.671), AKIEC (0.988 / 0.714).
  - **Temsil/ayrışabilirlik sorunu** (düşük AUC): MEL (0.912), BKL (0.942) — en düşük iki AUC; NV ile görsel benzerlik.
- Ortalama tahmin dağılımı önsele çok yakın: model NV'yi %70.3 oranında tahmin ediyor (gerçek %66.9; **+3.4 puan**), MEL/BKL/BCC'yi
  0.9–1.5 puan az tahmin ediyor. Ortalama NV olasılığı 0.691. Yani model kaba anlamda "NV'ye kaymış" değil; marjinal dağılımı
  train önselini taklit ediyor — argmax + önsel = doğruluk-optimal, BAcc-optimal değil (Menon ve ark. 2021, arXiv:2007.07314).

## 3. Kalibrasyon

- **Genel ECE 0.0886 ± 0.0064**, NLL 0.6015. Ortalama güven 0.920 vs acc 0.835 → **aşırı güven**.
- Güven histogramı (oran / isabet / ort. güven): (0.99, 1]: **%58.4** / 0.965 / 0.999 · (0.9, 0.99]: %17.7 / 0.775 / 0.958 ·
  (0.7, 0.9]: %13.0 / 0.620 / 0.810 · (0.5, 0.7]: %8.6 / 0.492 / 0.598 · ≤0.5: %2.3 / 0.493 / 0.431. Her kutuda güven > isabet
  (0.9–0.99 kutusunda 18 puan, 0.7–0.9'da 19 puan).
- Tahmin edilen sınıfta ortalama güven vs precision: MEL 0.822 vs 0.634 (**+19 puan**), BKL 0.858 vs 0.715 (+14), DF 0.764 vs 0.495 (+27),
  NV 0.953 vs 0.895 (+6), BCC 0.865 vs 0.832 (+3).
- Sınıf-içi (one-vs-rest, 15 kutu) ECE: NV 0.065, MEL 0.054, BKL 0.043, BCC 0.018, AKIEC 0.011, DF 0.008, VASC 0.004
  (azınlıkta küçük değer çoğunlukla p≈0 kütlesinden; tek başına iyi kalibrasyon kanıtı değil).
- Kaçırılan örneklerde gerçek sınıfa verilen olasılık medyanı: DF 0.027, BKL 0.047, BCC 0.061, MEL 0.062 → kaçırılan azınlık örneklerinin
  çoğu "kıl payı" değil; büyük kısmı yüksek güvenle yanlış.

### 3a. Post-hoc logit ayarı — **TEŞHİS AMAÇLI, SEÇİM YAPILMADI**
`argmax_j [ log p_j − τ·log π_j ]`, **τ = 1 sabit (tarama yapılmadı)**, π = train.csv sınıf frekansı. Bu bir varyant değildir;
leaderboard'a girmez; amaç dengesizlik hipotezinin sinyal gücünü ölçmektir. (Olasılıklar 6 ondalıkla kaydedilmiş; log için taban
5e-7 ve 1e-9 denendi, sonuçlar birebir aynı → yuvarlama sonucu etkilemiyor.)

| | baseline (argmax) | logit-ayarlı τ=1 (teşhis) | Δ |
|---|---:|---:|---:|
| val BAcc | 0.6961 ± 0.0069 | **0.7497 ± 0.0090** (0.7396 / 0.7524 / 0.7569) | **+5.4 puan** |
| val acc | 0.8347 ± 0.0112 | 0.7972 ± 0.0230 | −3.7 puan |
| değişen tahmin | — | %10.5 ± 1.2 | |
| recall MEL / NV / BCC / AKIEC / BKL / DF / VASC | 0.556 / 0.940 / 0.671 / 0.714 / 0.616 / 0.471 / 0.905 | 0.621 / 0.859 / 0.697 / 0.796 / 0.640 / **0.667** / 0.968 | |
| NV tahmin oranı | 0.703 | 0.615 | |

Yorum: kazancın büyük kısmı DF (+19.6 puan recall), AKIEC (+8.2), MEL (+6.5), VASC (+6.3) kaynaklı; NV recall −8.2 puan.
MEL recall yalnız 0.62'ye çıkıyor → MEL sorunu ağırlıkla önsel değil, ayrışabilirlik (bkz. §2). Not: `val_pred.csv` val-BAcc ile seçilmiş
epoch'tan geliyor; τ ve π val'den seçilmedi, dolayısıyla bu ölçümde ek bir val aşırı-uyumu yok, ama aynı küme hem epoch seçimi hem
teşhis için kullanıldı.

## 4. Metadata kırılımı

BAcc yalnız grupta bulunan sınıflar üzerinden hesaplandı (`bacc_mevcut_siniflar`); sınıf bileşimi farklı olduğundan gruplar arası
ham acc karşılaştırması yanıltıcıdır. Bu yüzden "bileşimden beklenen acc" (grup sınıf payı × genel sınıf recall'u) ve sınıf×grup recall verildi.

**dx_type (doğrulama türü)**

| dx_type | n | sınıf sayısı | NV payı | acc | BAcc (mevcut sınıflar) | bileşimden beklenen acc |
|---|---:|---:|---:|---:|---:|---:|
| histo | 781 | 7 | 0.47 | 0.716 ± 0.017 | **0.644 ± 0.007** | 0.769 |
| follow_up | 554 | 1 (NV) | 1.00 | 0.992 ± 0.002 | 0.992 | 0.940 |
| consensus | 158 | 4 | 0.55 | 0.865 ± 0.026 | 0.827 ± 0.048 | 0.807 |
| confocal | 11 | 1 (BKL) | 0 | 0.939 ± 0.053 | 0.939 | 0.616 |

Sınıf içi: **NV recall histo 0.868 ± 0.035 (n=365) vs follow_up 0.992 ± 0.002 (n=554)**; BKL recall histo 0.487 ± 0.060 (n=100) vs consensus
0.790 ± 0.057 (n=54) vs confocal 0.939 (n=11); DF histo 0.333 (n=10) vs consensus 0.667 (n=7). Histopatoloji-doğrulamalı örnekler
(klinik olarak şüpheli → biyopsi yapılmış) her sınıfta belirgin şekilde daha zor; acc, bileşimden beklenenin 5.3 puan altında.
Tüm MEL/BCC/AKIEC örnekleri histo (bu sınıflar için dx_type kırılımı bilgi taşımıyor).

**dataset (kaynak)**

| dataset | n | NV payı | acc | BAcc (mevcut sınıflar) | bileşimden beklenen acc | NV recall | MEL recall | BKL recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vidir_molemax | 601 | 0.93 | 0.966 ± 0.001 | 0.707 ± 0.025 | 0.918 | 0.991 | — | 0.679 (n=28) |
| vidir_modern | 532 | 0.58 | 0.779 ± 0.019 | 0.724 ± 0.034 | 0.800 | 0.887 | 0.581 (n=101) | 0.657 (n=72) |
| rosendahl | 331 | 0.34 | 0.684 ± 0.017 | **0.607 ± 0.018** | 0.737 | **0.839** | 0.533 (n=55) | 0.547 (n=64) |
| vienna_dias | 40 | 0.75 | 0.842 ± 0.014 | 0.483 ± 0.111 (4 sınıf, küçük n) | 0.854 | 0.933 | 0.667 (n=8) | — |

Rosendahl (Avustralya kaynağı; BCC 48/AKIEC 45 örneğin çoğu burada) en zor kaynak: acc bileşimden beklenenin 5.3 puan altında,
NV recall 0.839 (molemax 0.991). dx_type ile dataset karışık (molemax NV'lerinin çoğu follow_up) — ikisini ayırmak bu n ile mümkün değil.
Test'te training'de olmayan "external" kaynak (316 görüntü, `data_manifest.md`) var; kaynak-duyarlılığı test'te büyüyebilir.

**Yaş grubu**

| yaş | n | NV payı | acc | BAcc (mevcut) | MEL recall | BKL recall | BCC recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| <30 | 103 | 0.95 | 0.922 | 0.863 ± 0.191 (3 sınıf) | — | — | — |
| 30–44 | 341 | 0.87 | 0.887 | 0.675 ± 0.012 | **0.444** (n=24) | 0.467 (n=5) | 0.762 (n=7) |
| 45–59 | 542 | 0.77 | 0.863 | 0.659 ± 0.023 | **0.439** (n=41) | 0.539 (n=39) | 0.730 (n=21) |
| 60–74 | 340 | 0.43 | 0.756 | 0.682 ± 0.048 | 0.638 (n=70) | 0.641 (n=65) | 0.513 (n=26) |
| 75+ | 161 | 0.23 | 0.723 | 0.776 ± 0.004 | 0.604 (n=32) | 0.628 (n=52) | 0.764 (n=24) |
| eksik | 17 | 0.76 | 1.000 | — | — | — | — |

MEL recall genç-orta yaşta (30–59: 0.44) yaşlılardan (60+: 0.60–0.64) ~17–20 puan düşük: NV'nin yoğun olduğu yaş bandında MEL'in NV'ye
kaçırılması artıyor. Yaş, görüntüde olmayan bir önsel bilgi taşıyor (metadata füzyonu için sinyal).

**Lokalizasyon** (n ≥ 40 gruplar): upper extremity BAcc 0.574 ± 0.052 (BKL recall 0.310, n=14), foot 0.558 (3 sınıf), face 0.655 ± 0.095
(n=118; acc 0.684, NV payı 0.14), lower extremity 0.679 (BKL 0.440, n=25), back 0.742, abdomen 0.709 (MEL recall 0.333, n=14), trunk 0.719
(NV 0.980). Gövde/sırt NV'leri neredeyse hatasız; yüz ve üst ekstremitede BKL/AKIEC/MEL karışıklığı yoğun. Küçük n'li alt gruplar (ear, neck,
scalp, hand, genital, acral, unknown; n ≤ 36) tabloya ham olarak CSV'de bırakıldı, yorumlanmadı.

**Cinsiyet:** female BAcc 0.663 ± 0.008 (n=709) vs male 0.716 ± 0.014 (n=777). Fark MEL (0.484 vs 0.608) ve AKIEC (0.533 vs 0.839, n=20/29)
recall'undan; küçük n, yalnız not.

## 5. Seed varyansı

| sınıf | recall std (puan) | min–max aralığı (puan) | tek örnek = ? puan recall | 3 seed'de aynı tahmin oranı |
|---|---:|---:|---:|---:|
| BCC | **6.45** | 12.8 | 1.28 | 0.603 |
| DF | 5.88 | 11.8 | 5.88 | 0.647 |
| AKIEC | 5.40 | 10.2 | 2.04 | 0.592 |
| BKL | 5.05 | 9.7 | 0.61 | 0.636 |
| MEL | 3.28 | 6.0 | 0.60 | **0.512** |
| NV | 1.47 | 2.7 | 0.10 | 0.888 |
| VASC | 0.00 | 0.0 | 4.76 | 0.857 |
| tüm val | BAcc std 0.69 | 1.26 | | **0.791** |

- Seed'e en duyarlı sınıflar BCC, AKIEC, BKL (örnek sayısı cinsinden: BCC ≈ 5, BKL ≈ 8 görüntü std). DF'nin std'si = 1 görüntü (granülerlik).
- MEL örneklerinin yalnız %51'inde üç seed aynı kararı veriyor; NV→MEL hatası seed'ler arasında 35.3 ± 13.1 görüntü (en oynak hücre).
- **Teşhis (varyant değil):** 3 seed'in olasılık ortalaması val BAcc **0.7335** (+3.7 puan, tek koşum ortalamasına göre). Seed'ler arası
  karar uyuşmazlığı büyük; varyans azaltımı (A9/A11) gerçek bir hata kaynağı.

## 6. Eğitim dinamiği (`gecmis.csv`, 20 epoch)

| ölçü | değer |
|---|---|
| en iyi epoch | 16 / 16 / 20 (17.3 ± 2.3) |
| val BAcc en iyi | 0.6961 ± 0.0069 |
| val BAcc son epoch (`val_bacc_son_epoch`) | **0.6845 ± 0.0169** (0.6757 / 0.6738 / 0.7040) |
| val BAcc son 5 epoch ort. | 0.6749 ± 0.0050 |
| en iyi − son5 ort. (seçim iyimserliği) | **+2.1 ± 0.5 puan** |
| epoch'tan epoch'a |ΔBAcc| (son 10) | 2.0 ± 0.3 puan |
| val BAcc eğimi (son 5 epoch) | −0.0003 ± 0.0076 / epoch (plato) |
| val BAcc @ epoch 5 / 10 / 15 / 20 | 0.608 / 0.663 / 0.649 / 0.685 |
| train loss @ 5 / 10 / 15 / 20 | 0.467 / 0.318 / 0.239 / 0.174 (son 5 eğim −0.0115 / epoch; hâlâ düşüyor) |
| val NLL minimum | 0.5125 ± 0.0163, **epoch 7.7 ± 2.1** (10 / 7 / 6) |
| val NLL son epoch | 0.6414 ± 0.0467 (+0.13 minimumdan) |
| val makro AUC son / maks | 0.9638 / 0.9654 |

**Teşhis:** Eksik uyum değil, **olasılık düzeyinde aşırı uyum + BAcc'ta gürültülü plato.** Train CE (artırmalı) 0.17'ye inip düşmeye devam
ederken val NLL ~8. epoch'tan sonra yükseliyor (aşırı güven, §3 ile tutarlı); val BAcc ~10. epoch'tan itibaren 0.62–0.70 arasında
±2 puan sıçrıyor ve sistematik artmıyor. seed2'nin en iyi epoch'u 20 olsa da diğer iki seed'de son 5 epoch eğimi negatif; tek başına
"daha uzun eğitim gerekir" kanıtı değil. Sabit lr (çizelge yok) epoch-arası gürültünün olası nedeni; val-BAcc ile en iyi epoch seçimi
bu gürültüden ~2 puanlık iyimserlik topluyor (`KURULUM.md` satır 78'deki "+0–2 puan" öngörüsünün üst ucunda).

## 7. Lezyon başına çoklu görüntü (val)

- Val'de ≥2 görüntülü lezyon: **293** (676 görüntü, val'in %45'i).
- Aynı lezyonun tüm görüntülerine aynı tahmin: **%74.0 ± 3.7** lezyon; lezyonların %22.5 ± 3.1'inde görüntülerin bir kısmı doğru, bir kısmı yanlış.
- Sınıf bazında tutarlılık: VASC 0.94 (6 lezyon), NV 0.83 (147), BKL 0.68 (42), MEL 0.63 (59), BCC 0.62 ± 0.18 (23), AKIEC 0.61 ± 0.21 (11), DF 0.47 (5).
- Görüntü acc: çoklu-görüntülü lezyonlarda 0.736 ± 0.016 vs tek-görüntülü 0.915 ± 0.008. Bunun bir kısmı bileşim (çoklu grupta NV payı
  düşük), ama **sınıf içinde de** fark var: NV 0.879 vs 0.972, AKIEC 0.587 vs 0.847 (n=25/24), DF 0.364 vs 0.667 (n=11/6), BCC 0.641 vs 0.731.
  Çoklu görüntülü (farklı büyütme/açı) lezyonlar daha zor/atipik vakalar; histo-doğrulamayla örtüşüyor olabilir (dx_type kırılımıyla tutarlı).
- Teşhis: lezyon içi olasılık ortalamasıyla lezyon düzeyi acc 0.754 ± 0.025 (görüntü düzeyi 0.736). Resmî metrik görüntü başına olduğu
  için bu bir manipülasyon adayı değildir; yalnız tahmin kararlılığının (bakış açısı/ölçek değişimine duyarlılık) ölçüsüdür → TTA/artırma sinyali.

---

## 8. Sonuç — ölçülmüş zayıflıklar ve hedefleyen aileler

| # | Zayıflık (ölçülen) | Hedefleyen aile (`manipulasyon-kutuphanesi.md`) | Literatür beklenen etki (`literatur-cipa.md` §5) |
|---|---|---|---|
| Z1 | **Azınlık→NV kaçırma = BAcc kaybının %52'si** (→NV 15.8 ± 1.0 / 30.4 puan); DF recall 0.471, MEL→NV %32.5, DF→NV %27.5, BKL→NV %21.4. Yüksek AUC'li sınıflarda (DF 0.961, BCC 0.984, AKIEC 0.988) düşük recall = karar sınırı/önsel sorunu. Post-hoc τ=1 log-önsel çıkarımı **+5.4 puan** BAcc (0.696→0.750; teşhis). | **A5** kayıp/örnekleme: logit-ayarlı kayıp (Menon 2021), ters-frekans/CB ağırlık, LDAM-DRW, ağırlıklı örnekleme (A5/A10). A8 post-hoc logit ayarı = referans satırı (katkı değil). | Ters-frekans ağırlık **+2…+5** (Gessert 2018 Tab. II: 0.757→0.795, +3.8); batch balancing **+1…+4** (Gessert 2018 Tab. II: +3.2); LDAM-DRW **+1…+3** (ECL Tab. 1: +2.2, alt-küme); logit adjustment **+1…+3** (ECL Tab. 1: +2.0, alt-küme). Görülmemiş eşikler: >+8 / >+7 / >+6 / >+6. Focal −1…+1 (ECL Tab. 1: −0.8). |
| Z2 | **MEL↔NV ve BKL↔{NV,MEL} ayrışabilirliği**: MEL AUC 0.912, BKL AUC 0.942 (en düşük iki); MEL↔NV 90 görüntü/seed, BKL↔NV 51, BKL↔MEL 27; logit ayarıyla bile MEL recall yalnız 0.62. MEL recall 30–59 yaşta 0.44 vs 60+ 0.60–0.64. | **A4** çözünürlük/omurga (224→384), **A3** renk artırma/renk sabitliği, **A6** metadata füzyonu (yaş/lokasyon). | Çözünürlük 224→384 **+1…+3** (Gessert 2020 Tab. 1: B0 224 65.8 → B4 380 67.8, +2.0); metadata **0…+2** iç val (Gessert 2020 Tab. 1: +1…+2.8; resmî ISIC 2019 testinde −0.2); renk artırma/RandAugment **0…+2**, SoG **−1…+2** (ISIC 2018 DL ablasyonu bulunamadı → kutuphane-varsayilan). |
| Z3 | **Varyans ve seçim gürültüsü**: epoch-arası |ΔBAcc| 2.0 puan; en iyi − son5 ort. +2.1 puan; sınıf recall std'leri BCC 6.5 / AKIEC 5.4 / BKL 5.1 puan; 3 seed aynı karar %79 (MEL %51); 3-seed olasılık ortalaması teşhisi +3.7 puan. | **A11** eğitim rejimi (cosine lr + EMA, AdamW), **A9** ensemble/seed ortalaması (son itme). | Ensemble+TTA **+1…+3** (Karabiyik 2026 Tab. 10: 5-kat ensemble test +4.9; Gessert 2018: +3.4; MetaOptima +1.4). A11 için ISIC'e özgü sayı çıpada yok → kütüphane A11 tipik 0.2–1 puan (**kaynak: kutuphane-varsayilan**). |
| Z4 | **Aşırı güven / olasılıksal aşırı uyum**: ECE 0.089 ± 0.006; ort. güven 0.920 vs acc 0.835; tahminlerin %58'i >0.99 güvende; val NLL min epoch ~8 (0.513) → son epoch 0.641. | A5 (label smoothing), A11 (lr çizelgesi/erken durdurma). **M7 ikincil metrik**: A5 dengesizlik kartlarında ECE'nin bozulması izlenmeli. | Çıpada ISIC 2018 için kalibrasyon etkisi sayısı yok → hedef değil, **ödünleşim izleme metriği**. |
| Z5 | **Alt-grup zorluğu**: histo-doğrulamalı BAcc 0.644 vs consensus 0.827; NV recall histo 0.868 vs follow_up 0.992; rosendahl BAcc 0.607, NV recall 0.839 (molemax 0.991). Çoklu-görüntülü lezyonlarda tahmin tutarlılığı %74. | A3/A7 (renk sabitliği, kaynak kayması), A12 (iç-val → test iç/dış kırılımı; analiz bulgusu). | SoG **−1…+2** (kutuphane-varsayilan); test'te OOF→test düşüşü −4.5 puan (Karabiyik 2026, B4: 0.699→0.654) bağlam. |

**Önerilen hipotez ailesi sırası** (öncelik = hata kütlesi × başarı olasılığı / maliyet; `manipulasyon-kutuphanesi.md` sıralama ilkesi):
1. **A5 logit-ayarlı kayıp / ters-frekans ağırlık / ağırlıklı örnekleme** — en büyük hata kütlesi (Z1, 15.8 puan), ucuz, teşhis sinyali güçlü (+5.4).
   Her A5 kartı, kazancın "yalnız önsel kaydırma" olmadığını göstermek için **"baseline + post-hoc logit ayarı (τ=1)"** referans satırıyla
   da kıyaslanmalı (aksi halde eğitim-zamanı katkısı post-hoc eşik kaymasından ayırt edilemez).
2. **A4 çözünürlük 224→384** (Z2: MEL/BKL ayrışabilirliği; AUC'yi artırabilecek tek doğrudan aile) — maliyet orta (~×3 süre).
3. **A6 metadata füzyonu** (yaş/lokasyon; Z2 yaş etkisi) — ucuz ama test'e taşınma riski (Gessert 2020 resmî test −0.2), resmi_val'de metadata yok.
4. **A11 cosine+EMA** (Z3/Z4 gürültü ve aşırı güven) — ucuz; diğer kartların ebeveyn ayrımını da netleştirir.
5. **A3 renk artırma / renk sabitliği** (Z5 kaynak kayması; test'te "external" kaynak) — düşük beklenti.
6. Son itme: **A9 ensemble + A8 TTA** (Z3) — tablo kapatıcı, katkı değil.

## Kırmızı / sarı bayraklar

1. **SARI — seçim iyimserliği:** Raporlanan val BAcc (0.6961) aynı val'de en iyi epoch seçilerek elde edildi; son-5 ortalaması 0.6749
   (**−2.1 puan**), son epoch 0.6845. K4'te tüm kartlar aynı seçim kuralıyla kıyaslanmalı; tahlilde `val_bacc_son_epoch` ve son-5
   ortalaması ikincil sütun olarak okunmalı. Epoch-arası gürültü (2.0 puan) seed std'sinden (0.69) büyük → **< ~2 puanlık Δ'lar, n=3'te
   ayrım gücü zayıf.**
2. **SARI — logit-ayarı teşhisi literatür aralığının üstünde:** +5.4 puan, çıpadaki logit adjustment beklentisinin (+1…+3; ECL +2.0, farklı
   alt-küme) üstünde ama görülmemiş eşiğin (>+6) altında. Açıklama mekanik (argmax önsel taşıyor, val önseli = train önseli). Bir A5/LA kartı
   +5–6 civarı çıkarsa bu tek başına sızıntı işareti sayılmamalı; >+6 eşiği **gevşetilmez** (çıpa ilkesi), aşılırsa İNCELE.
3. **Bilgi — val↔test önsel farkı:** test'te azınlık sınıfları daha zengin (DF %2.9, VASC %2.3, BKL %14.4; NV %60.1; `data_manifest.md`).
   Önsel düzeltmeli yöntemlerin iç-val → test etkisi farklı olabilir; K5 kararında not edilmeli.
4. Bütünlük kırmızı bayrağı **yok**: tahmin dosyaları ↔ metrics.json birebir; sızıntı denetimi (manifest) temiz; test açılmadı.
