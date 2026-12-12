# Tekrar üretim kılavuzu

Üç düzey vardır. Her biri bir öncekinden daha fazla kaynak ister ve bir öncekinin sonuçlarını içerir.

| Düzey | Ne üretir | Gereken | Süre |
|---|---|---|---|
| **A** | Makaledeki bütün test istatistikleri (kayıtlı tahminlerden) | Python, CPU | ~1 dk |
| **B** | Test tahminlerinin kendisi (yayımlanan ağırlıklardan) | GPU, ISIC 2018 verisi, Release ağırlıkları | ~45 dk |
| **C** | Bütün deney (replikasyon, hipotez turları, test) | GPU, ISIC 2018 verisi | ≈ 35 GPU-saat (T4) |

Bütün komutlar, aksi belirtilmedikçe `deney/` klasöründen çalıştırılır.

---

## Ortam

```bash
git clone --recursive https://github.com/esmapasaoglu/isic2018-logit-adjustment.git
cd isic2018-logit-adjustment
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
cd deney
```

Özgün ortam Google Colab'dı: Tesla T4, Python 3.12, torch 2.14.1+cu130, timm 1.0.31. Tam kilit dosyası [`deney/env/requirements-colab.lock`](../deney/env/requirements-colab.lock), ortam raporu [`deney/env/ortam-colab.md`](../deney/env/ortam-colab.md). `--recursive`, rakip kodunu (timm, commit `43b549b`) alt modül olarak getirir.

---

## A · Test istatistiklerini yeniden hesapla

```bash
python scripts/k5_test_analiz.py --mod test --cikti /tmp/k5-test
python ../tools/sonuc_dogrula.py --beklenen sonuclar/k5-test --uretilen /tmp/k5-test
```

`k5_test_analiz.py`, 30 test koşumunun kayıtlı tahminlerini (`runs/*-test_s*/test_pred.csv`) okur. Seed-eşleştirilmiş farkları, sınıf-tabakalı bootstrap GA'larını (B = 10 000, sabit RNG tohumu) ve Holm düzeltmesini hesaplar, kırmızı bayrakları denetler. `sonuc_dogrula.py` sonucu repodaki kayıtlarla karşılaştırır.

Beklenen çıktı:

```
[k5-analiz] TEST P1: GECTI (A-olcutu) Delta +7.53 GA [+5.27, +9.89] Holm alt +4.97 p 0.0002 bayrak -
[k5-analiz] TEST P2: GECTI (A-olcutu) Delta +6.31 GA [+3.95, +8.77] Holm alt +3.95 p 0.0002 bayrak -
k5-test-karsilastirma.csv: BİREBİR
k5-test-kol-ozet.csv: BİREBİR
k5-test-kosum.csv: BİREBİR
```

Eşleştirilmiş t-testi p-değerleri scipy sürümleri arasında son ondalık basamakta (~10⁻¹⁷) farklılaşabilir. Doğrulayıcı bu yüzden göreli tolerans (10⁻⁹) kullanır. Bootstrap ve BAcc değerleri bit düzeyinde aynıdır.

**Makale analizleri (test sonrası keşif):** eğitimsiz logit ayarı, τ taraması, sınıf kırılımı, doğrulama–test uyumu ve metadata alt grupları.

```bash
python scripts/makale_posthoc_la.py
python scripts/makale_sinif_kirilim.py
python scripts/makale_val_test_uyum.py
python scripts/makale_hakem_ek.py && python scripts/makale_hakem_ek2.py
python scripts/makale_metadata_eksik.py
```

**Figür verileri** (repo kökünden):

```bash
python paper/figures/scripts/fig_forest.py deney paper
python paper/figures/scripts/fig_ladder.py deney paper
python paper/figures/scripts/fig_tau.py    deney paper
python assets/build_readme_figs.py          # README görselleri (tectonic + PyMuPDF)
```

---

## B · Test tahminlerini yayımlanan ağırlıklardan üret

1. Veriyi indirip doğrula ve önbelleği oluştur (bkz. [VERI.md](VERI.md)).
2. Ağırlıkları [v1.0.0 Release](https://github.com/esmapasaoglu/isic2018-logit-adjustment/releases/tag/v1.0.0) sayfasından indir, `SHA256SUMS` ile doğrula ve her `best.pt` dosyasını `MANIFEST.csv`'deki kaynak koşum klasörüne (`runs/<kaynak_run_id>/ckpt/best.pt`) yerleştir.
3. Ön-koşulları denetle, boru hattını yeniden üret ve testi değerlendir. Özgün sıra [`deney/colab/k5t_baslat.sh`](../deney/colab/k5t_baslat.sh) içindedir.

```bash
python scripts/k5_birim_kontrol.py --onbellek-384 data/onbellek_384 --onbellek-256 data/onbellek_256
python scripts/k5_test_degerlendir.py degerlendir --cihaz cuda --split val ...   # R1: val yeniden üretimi
python scripts/k5_test_degerlendir.py r1 --csv <R1 çıktısı>
python scripts/k5_test_degerlendir.py plan --cihaz cuda --veri-kok data --kuyruk k5t ...
python ../tools/kuyruk.py --kok . kos k5t
python scripts/k5_test_analiz.py --mod test
```

Belirlenimci değerlendirme yolu (SAPMA-1) betikte varsayılandır. Aynı T4 ve sürümlerle tahminler bit düzeyinde aynı çıkar. Farklı GPU'larda fp16 eşitlik durumlarında tek tük karar çevrilmeleri görülebilir (bkz. [PROTOKOL.md §3](PROTOKOL.md#3-tek-açılışlı-test-kilidi)).

---

## C · Bütün deney

Kuyruk dosyaları ([`deney/kuyruk/*.jsonl`](../deney/kuyruk)) ve aşama beklentileri ([`*.beklenti.json`](../deney/kuyruk)) koşumdan önce yazılmıştır. Her biri aynen yeniden koşturulabilir:

```bash
python ../tools/kuyruk.py --kok . kos <kuyruk-adı> --kademeli   # duman → ön-uçuş → tam; beklenti tutmazsa durur
python ../tools/kuyruk.py --kok . liste                         # durum
python ../tools/leaderboard.py --kok . --metrik val_bacc        # iç doğrulama leaderboard'u
```

| Sıra | Kuyruk | İçerik |
|---|---|---|
| 1 | `k3-baseline` | Rakip replikasyonu (duman, ön-uçuş, 3 tam) → `replikasyon_kapisi.py` |
| 2 | `tur1` | H01 (LA kaybı), H02 (ters-frekans CE), H03 (dengeli örnekleme) |
| 3 | `tur2`, `tur2b` | H04 (RandAugment), H05 (384 girdi), H06 (Shades of Gray) |
| 4 | `tur3`, `tur3-v2`, `tur3b` | Ablasyon A (önbellek kaynağı → **K**), H07 (kosinüs), H08; güç tohumları |
| 5 | `tur4y`, `tur4y-r` | H09-384 (metadata), B384 adalet kolu, K tohum 3–4 (yedek mod) |
| – | `tur4a`, `tur4b` | Tur 4 ana mod planı; ön-kayıtlı kapı (a) tetiklendiği için yedek moda geçildi, **koşulmadı** |
| 6 | `k5a`, `k5a-v2`, `k5a-r` | K5 ablasyonu: B384-meta, H09@K (iç doğrulama) |
| 7 | `k5t` | Tek açılışlı test (B düzeyi) |

Her kuyruğu Colab'da başlatan özgün betikler [`deney/colab/`](../deney/colab) altındadır. Bu betikler Drive senkronu ve VM kaybına karşı kurtarma adımlarını da içerir; yolları (`/content/...`) kendi ortamınıza göre uyarlayın. Turların gerçek akışı, arızalar (VM kayıpları, kurtarma kuyrukları) ve GPU bütçesi [`deney/gunluk/deney-gunlugu.md`](../deney/gunluk/deney-gunlugu.md) içinde kayıtlıdır.

**Rastgelelik:** Tohumlar kuyruk satırlarındadır (`seed`). Bölme tohumu 42, bootstrap tohumu 20261203'tür. cuDNN `benchmark` modunda eğitimler çalıştırmalar arasında bit düzeyinde aynı olmayabilir. Raporlanan değişkenlik bu yüzden tohum yayılımıdır (± SD).
