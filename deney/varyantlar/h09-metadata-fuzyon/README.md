# h09-metadata-fuzyon — H09 hasta metadata füzyonu (`hipotezler/H09.md`; ⚠ protokol-sınırı kartı, şef onayı `orkestrasyon_durumu.md` K4a tur4)

**Ebeveynden (K = `h05-abl-a-onbellek384-img224`) farkı (tek cümle):** modele yaş/cinsiyet/konum metadata dalı (2 × [Linear 256 → BN1d → ReLU → Dropout 0.4], eğitimde grup başına p=0.1 eksik maskesi) eklenir ve baş `Linear(1280 + 256, 7)` olur; görüntü hattı, kayıp, optimizasyon, önbellek, 20 epoch, seçim kuralı ve argv K ile aynıdır.

- Kod: `kos.py` → K sarmalayıcısı modül olarak yüklenir ve **K'nin `main()`'i çağrılır** (denetimler aynen); `R.main` süresince `R.LezyonVeriOnbellek` → `MetaVeriOnbellek` (4. kanal `[3, 0, :18]` = metadata) ve `timm.create_model` → `MetaFuzyon` (B0 `num_classes=0` + dal + baş). Çıkışta ikisi geri alınır. `scripts/rakip_kos.py` değişmez; `--metadata` kancası kullanılmaz.
- Öznitelikler (18): `yas_z, yas_eksik, sex_male, sex_female, loc_<train.csv'deki 'unknown' dışı 14 konum>`; yaş ort./std ve konum sözlüğü yalnız `train.csv`'den; val metadata'sı `val.csv` satırlarından; `resmi_val` metadata'sızdır (tüm-eksik kodlama, yalnız rapor). Okunan sütunlar yalnız `age`, `sex`, `localization` — kaynak/edinim sütunları okunmaz (birim kontrol: dinamik erişim kaydı + Grep).
- Ek çıktılar: `meta_config.json` (öznitelik listesi, sözlük, eksik oranları, ilk eğitim batch'i denetimi, model param sayısı), `metadata_degerlendirme.json` (en iyi ckpt ile val: tam / tüm-maskeli / yaş-maskeli BAcc + AUC; metrics.json'a girmez), `bellek_meta.json` (`varyant` düzeltilmiş), `kayip_meta.json` (H01).
- GEÇERSİZ korumaları (SystemExit): öznitelik sayısı ≠ 18; val yaş-eksik oranı > %2; `param_sayisi` ≤ 4 016 515 (beklenen 4 089 987 = K + 73 472); ilk eğitim batch'inde metadata tüm-sıfır.
- **Yedek mod (ebeveyn H05):** aynı `kos.py`, argv `--img 384` → H05 sarmalayıcısının `main()`'i çağrılır; varyant adı `h09-metadata-fuzyon-384` (ayrı leaderboard havuzu).
- Metadata-tek teşhis: `python scripts/tur4_metadata_tek.py` (CPU; lojistik regresyon, aynı 18 öznitelik; `sonuclar/tur4-metadata-tek.csv`).
- Koşum:
  ```
  python varyantlar/h09-metadata-fuzyon/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> \
     --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2 --loss la_tau1 --img 224
  ```
- Birim kontrol: `python scripts/tur4_birim_kontrol.py` (K1a–K1i).
- **K5 eki (2026-12-03):** `MetaVeriOnbellek.meta_vektoru`'na yalnız değerlendirme için `cinsiyet_maskeli` / `konum_maskeli` modları eklendi (`yas_maskeli` kalıbı; eğitim yolu ve koşum sonu `metadata_degerlendirme.json` değişmedi). Kullanan: `scripts/k5_konum_maskeli.py`, `scripts/k5_test_degerlendir.py`. Tek-fark kanıtı: `scripts/k5_birim_kontrol.py` K0b. K5 ana-mod koşumu (H09@K) kuyruğu: `kuyruk/k5a.jsonl` (tur4a/tur4b satırlarıyla birebir).
