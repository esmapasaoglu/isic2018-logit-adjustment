# h04-randaugment (kart: `hipotezler/H04.md`)

**Ebeveynden (`h01-la-kayip`) farkı (tek cümle):** eğitim artırma hattına (yalnız train) timm RandAugment `rand-m9-mstd0.5-inc1` eklenir, renk titreşimi 0.2 `force_color_jitter=True` ile korunur; kayıp (LA τ=1), değerlendirme, optimizasyon, 224 px, `onbellek_256`, seed'ler ebeveynle aynı.

- Kod: `kos.py` → `varyantlar/h01-la-kayip/kos.py` `importlib` ile modül olarak yüklenir (`la_tau1` kaydı; KayipLA kopyalanmaz) → `rakip_kos.ARTIRMALAR["randaug_m9"]` → `rakip_kos.main()`. `scripts/rakip_kos.py` ve `rakip/` değiştirilmez.
- **Uygulama notu (kart metniyle fark, davranış aynı):** kart `create_transform(..., force_color_jitter=True)` diyor; timm 1.0.31'de `create_transform` bu argümanı kabul etmez (TypeError). Bayrak yalnız `create_transform`'un eğitim dalında çağırdığı `timm.data.transforms_factory.transforms_imagenet_train`'de vardır → aynı fonksiyon, `create_transform`'un ilettiği değerlerle doğrudan çağrılır. Eşdeğerlik birim kontrolde: `auto_augment=None` iken dizge ve aynı tohumla üretilen tensörler `rakip_kos.artirma_standart` ile bit-bit aynı (`scripts/tur2_birim_kontrol.py` K1b).
- Eğitim hattı: `RRC(224, 0.08–1.0) → HFlip 0.5 → VFlip 0.5 → RandAugment(n=2, m=9, mstd=0.5, p=0.5, inc ops) → ColorJitter(0.8–1.2 ×3) → ToTensor → Normalize`. Log'da `[rakip] egitim donusumu:` satırında **RandAugment ve ColorJitter birlikte** görünür; biri yoksa koşucu `SystemExit` ile durur (duman BAŞARISIZ).
- Komut farkı (ebeveyne göre tek argüman): `--aug randaug_m9` (koşucu bu argüman ve `--loss la_tau1` yoksa reddeder — plasebo koruması).
- Ek çıktı: `{RUN_DIR}/artirma_meta.json` (RandAugment işlem listesi, n, m, mstd, p, hat dizgesi); ebeveynden devralınan `kayip_meta.json`.
- Koşum (WS kökünden; kuyrukta `scripts/tur2_kuyruk_olustur.py` üretir):
  ```
  python varyantlar/h04-randaugment/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} \
     --seed <s> --asama 3 --epoch 20 --onbellek <onbellek_256> --cihaz cuda --workers 2 --loss la_tau1 --aug randaug_m9
  ```
- Birim kontrol: `python scripts/tur2_birim_kontrol.py` (K1a–K1e).
