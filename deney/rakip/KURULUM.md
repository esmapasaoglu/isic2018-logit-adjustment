# Rakip Kurulumu (K3) — timm EfficientNet-B0, düz CrossEntropy

*rakip-kurucu · 2026-12-01 · hesaplama hedefi D (Google Colab, Tesla T4 15 GB, 2 vCPU, 12 GB RAM; `env/ortam-colab.md`)*

## 1. Rakip ve sabitleme (R1)

| Alan | Değer |
|---|---|
| Rakip | "timm standart pipeline" (konu.md): ImageNet ön-eğitimli EfficientNet-B0 + düz CE + standart artırma |
| Kabul görmüş implementasyon | huggingface/pytorch-image-models (timm), Wightman doi:10.5281/zenodo.4414861 |
| Sürüm / commit | **v1.0.31 @ `43b549bfe9d680bc94284cfd0b611152d18e97d7`** (`rakip/pytorch-image-models`, `git describe` = v1.0.31; `timm/version.py` = 1.0.31) |
| Ağırlık | `efficientnet_b0.ra_in1k` (HF hub `timm/efficientnet_b0.ra_in1k`; yalnız ImageNet-1k, in22k yok) |
| Rakip koduna dokunuldu mu | Hayır (`rakip/YAMALAR.md`: yama yok) |
| Sarmalayıcı / metrik köprüsü | `scripts/rakip_kos.py` (timm'i import eder; eğitim döngüsü + metrik + tahmin dosyaları) |
| Sürüm kilidi | `rakip_kos.py` `timm.__version__ != 1.0.31` ise koşmaz |
| Kilitler | `env/requirements.lock` (yerel CPU), `env/requirements-colab.lock` (Colab defteri hücre c üretir) |

## 2. Kurulum komutları (kopyala-çalıştır)

### 2.1 Yerel (Windows 11, yalnız CPU duman testi; GPU yok)
```bash
# WS kökünden (Git Bash). Not: venv WS altında DEĞİL — torch başlık dosyaları Windows MAX_PATH (260)
# sınırını aşıyor (WS yolu zaten ~100 karakter; ilk deneme "No such file ... mem_eff_attention ..." ile kırıldı).
git clone https://github.com/huggingface/pytorch-image-models rakip/pytorch-image-models
git -C rakip/pytorch-image-models checkout 43b549bfe9d680bc94284cfd0b611152d18e97d7
python -m venv C:/Users/1esma/.venvs/isic34-rakip           # Python 3.12.10
V=C:/Users/1esma/.venvs/isic34-rakip/Scripts/python.exe
$V -m pip install --upgrade pip
$V -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # torch 2.15.0+cpu, torchvision 0.29.2+cpu
$V -m pip install ./rakip/pytorch-image-models "pandas==2.3.*" scikit-learn pillow    # timm 1.0.31 pinli klondan
# pandas 3.x DLL'leri Windows Uygulama Denetimi'nce engelleniyor → 2.3.3 (rakip_kos.py pandas kullanmıyor)
$V -m pip freeze   # → env/requirements.lock
```
Doğrulama: `torch 2.15.0+cpu · torchvision 0.29.2+cpu · timm 1.0.31 · sklearn 1.9.1 · numpy 2.5.4 · pillow 13.0.0 · cuda False`.

### 2.2 Colab (eğitim; `colab/isic34_k3.ipynb`)
Torch **Colab'ın ön-kurulu sürümü** kullanılır (2.14.1+cu130, CUDA 13.0, Python 3.13.16) — yeniden kurulmaz.
```bash
pip install -q timm==1.0.31          # PyPI v1.0.31 = aynı tag; saf Python tekerleği, Python>=3.10 (3.13 uyumlu)
python -c "import timm,torch; assert timm.__version__=='1.0.31'; print(torch.__version__, torch.cuda.is_available())"
pip freeze > env/requirements-colab.lock
```
Defter (c) hücresi torch sürümünün timm kurulumundan önce/sonra aynı kaldığını assert eder.

## 3. Protokol (R3) — eşlenen kaynak ve seçimler

**Eşlenen kaynak:** Karabiyik ve ark. 2026, *Sensors* 26:7198, Tablo 4, "EfficientNet-B0, standard head"
(BAcc **65.83 ± 1.88**, ACC 82.34 ± 0.13, makro-F1 67.76 ± 1.15; 3 seed; çıpa A1, `notlar/literatur-cipa.md`).
Protokol ayrıntıları makalenin PMC tam metninden okundu (PMC13808043, 2026-12-01): 224×224 yeniden boyutlandırma +
ImageNet normalizasyonu; batch 32; Adam, sabit lr 1e-4, çizelge yok, dondurma yok; 20 epoch; yatay + dikey çevirme +
renk titreşimi (parlaklık/kontrast/doygunluk 0.2); ağırlıklı örnekleme yok; FP32; son epoch modeli; timm 1.0.29.
Bu kaynak epoch/optimizer/lr/batch'i verdiği için şefin "kaynakta yoksa AdamW 3e-4 wd 0.05" yedeği **kullanılmadı**.

| Ayar | Değer (bizim) | Kaynak |
|---|---|---|
| Model | `efficientnet_b0.ra_in1k`, 7 sınıflı yeni doğrusal baş (timm `num_classes=7`), drop_rate 0, drop_path 0 (timm varsayılanı) | Karabiyik T4 (B0 standart baş) |
| Girdi | 224 px; ImageNet ortalama/std; bicubic (modelin `pretrained_cfg`'si) | Karabiyik / timm |
| Eğitim artırması | timm `create_transform(is_training=True)`: RandomResizedCrop 224 (ölçek 0.08–1.0, oran 3/4–4/3) → yatay çevirme p=0.5 → dikey çevirme p=0.5 → ColorJitter(0.2, 0.2, 0.2) → normalize; RandAugment/AutoAugment yok, random erasing yok | Çevirme + renk: Karabiyik; RRC: şef kararı ("standart augmentation (RandomResizedCrop …)"), ölçek/oran timm varsayılanı |
| Değerlendirme dönüşümü | timm `create_transform(is_training=False, crop_mode='squash', crop_pct=1.0)` = 224×224'e yeniden boyutlandırma (kırpma yok) | Karabiyik ("yalnız yeniden boyutlandırma + normalizasyon") |
| Kayıp | `nn.CrossEntropyLoss()` — sınıf ağırlığı yok, label smoothing yok | Rakip tanımı |
| Örnekleme | `shuffle=True`, dengeli örnekleyici yok, `drop_last=False` | Karabiyik |
| Optimizer | timm `create_optimizer_v2(opt='adam', lr=1e-4, weight_decay=0)` | Karabiyik (wd raporlanmamış → PyTorch Adam varsayılanı 0) |
| LR çizelgesi | sabit (ısınma yok) | Karabiyik |
| Batch / epoch | 32 / 20 | Karabiyik |
| Hassasiyet | AMP float16 autocast + GradScaler (yalnız CUDA); channels_last | Şef kararı (hız) |
| Model seçimi | `val.csv` balanced accuracy'si en yüksek epoch (eşitlikte erken); son epoch değeri ayrıca `val_bacc_son_epoch` | Sözleşme M4 (seçim val'de) |
| Seed | 0, 1, 2 — `random`, `numpy`, `torch`, `cuda`, DataLoader `generator` + `worker_init_fn` | R5 |
| Veri yükleme | `num_workers=2` (Colab 2 vCPU), `pin_memory`, `persistent_workers` | Donanım |
| Görüntü önbelleği | `scripts/onbellek_olustur.py`: train+val+resmi_val bir kez 341×256'ya (kısa kenar 256, PIL bicubic antialias) küçültülüp uint8 memmap (2.49 GiB); baseline ve TÜM varyantlar aynı önbelleği okur (`--onbellek`) | Şef kararı (2 CPU) |
| Metrik | BAcc = `sklearn.balanced_accuracy_score(y, argmax p)` (ISIC 2018 T3 resmî metriği, eşiksiz argmax); makro AUC = sınıf başı OvR AUC ortalaması | literatur-cipa §1.3 |

### Protokol farkları (Karabiyik 2026 Tab.4'e göre) — gerekçe ve beklenen etki

| # | Fark | Karabiyik 2026 | Bizim | Gerekçe | Beklenen etki (val BAcc) |
|---|---|---|---|---|---|
| 1 | Değerlendirme kümesi | 5-kat StratifiedGroupKFold (lezyon), havuzlanmış OOF, 10 015 görüntü | Tek lezyon-gruplu, tabakalı %15 iç val (1 504; DF 17, VASC 21); eğitim 8 511 | K2 split (V3/V4); test kilitli, seçim val'de | Eğitim verisi %85 (onlarda %80) → hafif +; tek kat → seed varyansı daha büyük (DF/VASC az örnek) |
| 2 | Eğitim kırpması | Kırpma yok, 224×224 yeniden boyutlandırma | RandomResizedCrop (timm varsayılanı ölçek 0.08–1.0) | Şef/kullanıcı: "standart augmentation (RRC)"; timm standart pipeline'ı | Belirsiz: düzenlileştirme (+) ↔ küçük ölçekli kırpmalarda lezyonun kısmen dışarıda kalması (−); 20 epoch'ta eksik uyum riski |
| 3 | Model seçimi | Son (20.) epoch | En iyi val-BAcc epoch'u | Sözleşme: seçim val'de | İyimser seçim yanlılığı ≈ +0–2 puan; `val_bacc_son_epoch` ile Karabiyik-uyumlu sayı da raporlanır |
| 4 | Hassasiyet | FP32 | AMP fp16 | T4 hız | İhmal edilebilir |
| 5 | Kaynak çözünürlük | Orijinal 600×450 | 341×256 önbellek | Colab'da 2 vCPU: JPEG çözme darboğazı. Yerel ölçüm (2 işçi, aynı artırma): JPEG 111 img/s → önbellek 258 img/s (×2.3) | Değerlendirme: ihmal edilebilir (her iki yol 224×224'e iner). Eğitim: RRC kırpması kaynakta 224'ten küçük kalırsa yukarı örneklenir. Önbellekte bu, alan oranı <0.58 olan kırpmalarda olur (orijinalde <0.19). Bu yüzden kırpmaların ~%54'ü hafif bulanık (orijinalde ~%12). Etki küçük bekleniyor, yönü −. Bütün kollar aynı önbelleği kullanır, kol karşılaştırması etkilenmez |
| 6 | Seed değerleri | 42, 43, 44 | 0, 1, 2 | Proje standardı | Yok (yalnız rastlantı) |
| 7 | timm / torch | timm 1.0.29, PyTorch 2.15 nightly, RTX 5090 Laptop | timm 1.0.31, torch 2.14.1+cu130, T4 | Pin (R1); Colab ön-kurulu | İhmal edilebilir |
| 8 | Ön-eğitim etiketi | "ImageNet" (etiket belirtilmemiş) | `ra_in1k` | timm'in B0 için varsayılan in1k ağırlığı | Bilinmiyor; küçük |
| 9 | Determinizm | Raporlanmamış | `cudnn.benchmark=True`, deterministik kapalı → seed bağlı ama koşumlar bit-bit tekrarlanamaz | Hız. Tam determinizm (`cudnn.deterministic`, `use_deterministic_algorithms`) ≈ %10–30 yavaşlama getirir, istenirse ayrı bayrakla eklenir | Seed içi küçük oynama |
| 10 | Kısaltma | — | **Yok.** Tam koşum (aşama 3) 20 epoch, tam veri; `metrics.json` `tam_protokol=1` taşır. Duman (2 epoch, alt küme) ve ön-uçuş (3 epoch) ayrı varyant adlarıyla (`baseline-duman`, `baseline-onucus`) kayda girer, baseline ortalamasına karışmaz | M8 | — |

**Saman adam denetimi:** Karabiyik reçetesi, literatür notunun da belirttiği gibi kısa ve zayıf bir rejim
(sabit lr, 20 epoch). Bunu bilerek eşledik: çıpa A1 bu reçeteyle ölçülmüş ve replikasyon bu sayıyı hedefliyor.
Kapatılmış bir augmentation yok. lr, kaynakta yazan değerin kendisi; düşürülmedi. K4'te bir varyant baseline'ı
geçerse ve hakem "baseline ayarlanmamış" itirazı getirirse aynı arama bütçesiyle bir `baseline_tuned` koşulur (M3).
Bunun için gereken bayraklar `rakip_kos.py`'de hazır: `--optim adamw --wd 0.05 --zamanlayici cosine --isinma-epoch N --epoch N`.

## 4. Metrik köprüsü — `scripts/rakip_kos.py`

Argümanlar: `--veri-kok` (isic2018 kökü), `--splits` (data/splits), `--onbellek`, `--run-dir` (`{RUN_DIR}`) / `--out`,
`--seed`, `--asama {1,2,3}` (ön-ayar: 1 → 2 epoch + 700/350 alt küme; 2 → 3 epoch; 3 → 20 epoch), `--epoch`, `--max-ornek`,
`--max-val`, `--model`, `--img`, `--batch`, `--lr`, `--optim`, `--wd`, `--zamanlayici`, `--rrc-olcek`, `--hflip`, `--vflip`,
`--renk-titresim`, `--cihaz {cuda,cpu}` (sessiz düşüş yok; cuda yoksa hata), `--amp/--no-amp`, `--workers`.
Varyant kancaları (varsayılan = baseline; K4'te genişletilir): `--loss ce`, `--sampler yok`, `--aug standart`, `--metadata yok`
(`KAYIPLAR` / `ORNEKLEYICILER` / `ARTIRMALAR` sözlükleri).

Çıktılar (`{RUN_DIR}`):
- `metrics.json` (düz): **`val_bacc`** (ana), `val_auc_makro`, `val_acc`, `val_f1_makro`, `val_nll`, `val_ece`,
  `val_bacc_son_epoch`, `val_bacc_resmi_val`, `val_auc_makro_resmi_val`, `val_acc_resmi_val`, `val_recall_<MEL…VASC>`,
  `en_iyi_epoch`, `epoch_sayisi`, `tam_protokol`, `asama`, `n_train`, `n_val`, `egitim_sure_sn`, `toplam_sure_sn`,
  `epoch_sure_ort_sn`, `egitim_goruntu_per_sn`, `param_sayisi` (4 016 515), `onbellek_kisa_kenar`, `workers`,
  `gpu_bellek_max_mb`, `cihaz`, `alt_grup` {recall_*, auc_*}. NaN olan anahtar yazılmaz. `test*` anahtarı assert ile yasak.
- `progress.json`: `adim` (=tamamlanan epoch), `epoch`, `iter`, `loss`/`train_loss`, `val_bacc`, `val_auc_makro`,
  `en_iyi_val_bacc` (her 50 iterasyonda + her epoch sonunda) → `kosum.py --kural`.
- `val_pred.csv`, `resmi_val_pred.csv`: `image_id, gercek, tahmin, gercek_idx, tahmin_idx, p_MEL … p_VASC` (en iyi epoch).
- `gecmis.csv` (epoch eğrisi), `rakip_config.json` (tüm ayarlar, sürümler, split hash'leri, dönüşümlerin metni), `ckpt/best.pt`.
- Kilit: yalnız `train/val/resmi_val.csv` okunur (adında "test" geçen split reddedilir); split sha256'ları
  `isic2018_seed42.json`'a karşı doğrulanır. K5 değerlendirmesi UYGULANMADI (TODO; ayrı dosya `test_kilitli.json`).

## 5. Duman testi (yerel CPU) — 2026-12-01

```bash
# WS kökünden
export PYTHONIOENCODING=utf-8 HF_HOME="$PWD/data/hf_cache"
V=C:/Users/1esma/.venvs/isic34-rakip/Scripts/python.exe; SK=../tools
$V scripts/onbellek_olustur.py --veri-kok data/isic2018 --splits data/splits --cikti data/onbellek_256 --kisa-kenar 256 --isci 8   # 10 208 görüntü, 49 s, 2.49 GiB
$V $SK/kosum.py --kok . --varyant yerel-cpu-duman --seed 0 --asama 1 --zaman-siniri-dk 15 \
   --kural '{"nan_kes":true,"sabit_sn":600,"ilerleme_zorunlu_sn":600}' -- \
   $V scripts/rakip_kos.py --veri-kok data/isic2018 --onbellek data/onbellek_256 --splits data/splits --run-dir {RUN_DIR} \
   --seed 0 --asama 1 --epoch 2 --max-ornek 200 --max-val 150 --cihaz cpu --workers 2
```
Sonuç: `runs/20261201-161247_yerel-cpu-duman_s0`, **BİTTİ rc=0, metrics var**, 181.7 s (eğitim 154 s).
Alt küme 205 train / 156 val, 2 epoch (14 iterasyon). Sonuçlar: val_bacc 0.168, val_auc_makro 0.596,
val_acc 0.474, resmi_val BAcc 0.135. Bu kısalıkta şans düzeyine (0.143) yakın olması beklenen bir durum; amaç
kod yolunun uçtan uca çalıştığını görmekti. İlk epoch kaybı 3.72. ln 7 = 1.95'ten yüksek, çünkü timm yeni baş
katmanını `_init_weight_goog` ile görece büyük ağırlıklarla başlatıyor. 2. epoch'ta kayıp 2.75'e indi.
Bu koşum `yerel-cpu-duman` varyantıdır; baseline leaderboard'una ve replikasyon kapısına girmez.

Veri hattı hız ölçümü (yerel, 2 işçi, eğitim artırması, 1 600 görüntü): JPEG 110.7 img/s, önbellek 258.1 img/s.

## 6. Colab kuyruğu (aşama 3'ü şef başlatır; bu ajan başlatmadı)

- Beklenti (ön-kayıt, kuyruktan ÖNCE yazıldı): `kuyruk/k3-baseline.beklenti.json`
- Kuyruk: `kuyruk/k3-baseline.jsonl`, 6 koşum (`scripts/k3_kuyruk_olustur.py` üretir, idempotent):

| aşama | varyant | seed | ayar | zaman sınırı | canlı kural |
|---|---|---|---|---|---|
| 1 duman | baseline-duman | 0 | 2 epoch, 700 train / 350 val | 15 dk | nan_kes, sabit_sn 600, ilerleme_zorunlu_sn 900 |
| 2 ön-uçuş | baseline-onucus | 0, 1 | 3 epoch, tam veri | 25 dk | + min_adim 2, alt_sinir val_bacc 0.20 |
| 3 tam | baseline | 0, 1, 2 | 20 epoch, tam veri | 60 dk | + min_adim 3, alt_sinir val_bacc 0.25, sabit_sn 900 |

Her satırda `--gpu-zorunlu` var. Komutlar WS'ye göreli (`scripts/rakip_kos.py`, `data/splits`). Mutlak yollar
yalnız `--veri-kok /content/isic34/data/isic2018` ve `--onbellek /content/isic34/data/onbellek_256`.
Yeniden üretmek için:
`python scripts/k3_kuyruk_olustur.py --kok . --sk ../SK --veri-kok /content/isic34/data/isic2018 --onbellek /content/isic34/data/onbellek_256`
Git Bash'te `/content/...` yolları için `MSYS_NO_PATHCONV=1` gerekir. Yoksa yollar `C:/Program Files/Git/content/...`
biçimine çevriliyor. Bu bir kez yaşandı ve `--zorla` ile düzeltildi.

**Süre tahmini (T4, 2 vCPU):** koşum hızını veri hattı belirliyor. Yerel çekirdekte 258 img/s ölçüldü. Colab
vCPU'larında ~130–260 img/s bekleniyor, bu da epoch başına ~35–65 s (eğitim) + ~5 s (val + resmi val) eder.
Aşama 3: 20 epoch ≈ 12–22 dk/seed → 3 seed ≈ **40–65 dk**. Aşama 1 + 2 ≈ 5–10 dk. Önbellek oluşturma ≈ 3–5 dk.
**Toplam ≈ 1–1.5 saat, ≈ 1.3 GPU-saat** (bütçe 60).
Gerçek süreler damgalardan (`egitim_sure_sn`, `epoch_sure_ort_sn`) bu bölüme işlenecek.

### Toplam süre (R6) — koşum sonrası doldurulacak
| koşum | donanım | eğitim süresi | not |
|---|---|---|---|
| yerel-cpu-duman s0 | Windows 11, AMD Ryzen (8 çekirdek), CPU | 154 s (toplam 182 s) | 205 görüntü, 2 epoch |
| k3-baseline (6 koşum) | Colab T4 | — | şef doldurur (`kosum.py durum`) |

## 7. Colab iş akışı (Drive yok)

1. Yerelde paket: `python scripts/colab_paket.py --kok . --sk ../tools --cikti colab/isic34_ws_paket.zip`
   (veri, `test.csv`, `data/denetim`, runs ve ağırlıklar HARİÇ; 10 MB sınırı betikte denetlenir).
2. Colab'da `colab/isic34_k3.ipynb`: (b) paketi yükle (`/content/isic34/WS` + `/content/isic34/SK`) → (a) ortam raporu →
   (c) `pip install timm==1.0.31` + `env/requirements-colab.lock` → (d) `veri_indir.py --hedef /content/isic34/data`
   (idempotent, SHA256) + `onbellek_olustur.py` → (e) kuyruk oluştur + `kuyruk.py --kok . kos k3-baseline --kademeli`
   → (f) durum/özet → (g) `runs_paketle.py --ckpt` + `files.download`.
3. Yerelde birleştirme: `python scripts/runs_ac.py --kok . --zip <runs_*.zip> --zip <ckpt_*.zip>`. Mevcut kayıtlar
   ezilmez. Farklı içerikli dosya `.colab-<zaman>` adıyla yanına yazılır ve çıkış kodu 1 olur.
   Sonra `kosum.py --kok . durum` ve `replikasyon_kapisi.py` çalıştırılır.
