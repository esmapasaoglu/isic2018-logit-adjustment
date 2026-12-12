# h08-geometrik-ra (kart: `hipotezler/H08.md`)

**Ebeveynden (`h05-cozunurluk-384`) farkı (tek cümle):** eğitim artırma hattına (yalnız train) yalnız-geometrik RandAugment (`rand-m9-mstd0.5-inc1`, işlem kümesi Rotate / ShearX / ShearY / TranslateXRel / TranslateYRel; n=2, p=0.5) RRC+flip'ten sonra, ColorJitter'dan önce eklenir; CJ 0.2, değerlendirme, kayıp, optimizasyon, 384 px + `onbellek_384`, seed'ler ebeveynle aynı.

- Kod: `kos.py` → `varyantlar/h05-cozunurluk-384/kos.py` modül olarak yüklenir (H01 `la_tau1`, `onbellek_denetle`, `_bellek_yaz`; kopya yok). H05'in `main()`'i `aug == "standart"` şartı koyduğundan **çağrılmaz**; sarmalayıcı aynı denetimleri kendisi yapar (`--img 384`, `--loss la_tau1`, `sampler=yok`, önbellek-384) + `--aug geo_randaug_m9` ve `--zamanlayici sabit` zorunlu → `R.ARTIRMALAR["geo_randaug_m9"]` → `R.main()` (`finally`: `bellek_meta.json`, `varyant=h08-geometrik-ra`).
- Hat: `ebeveyn_hatti()` = `transforms_imagenet_train(auto_augment=None)` (rakip `artirma_standart` ile dizge + tensör bit-bit aynı; birim kontrol K2b) → son flip'ten hemen sonra `rand_augment_transform("rand-m9-mstd0.5-inc1", aa_params, transforms=GEO)`; `aa_params` timm formülü (`translate_const=int(384·0.45)=172`, `img_mean=(124, 116, 104)`, `interpolation=bicubic`).
- Duman kapısı (koşucu içinde `SystemExit`): RandAugment işlem adları **tam olarak** GEO değilse / fotometrik işlem varsa / ColorJitter yoksa / sıra RRC→flip→RA→CJ değilse.
- Ek çıktı: `{RUN_DIR}/artirma_meta.json` (işlem listesi, n, m, mstd, p, `aa_params`, hat dizgesi), `bellek_meta.json`, `kayip_meta.json`.
- Komut farkı (ebeveyne göre tek argüman): `--aug geo_randaug_m9`.
- Koşum:
  ```
  python varyantlar/h08-geometrik-ra/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> \
     --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2 --loss la_tau1 --img 384 --aug geo_randaug_m9
  ```
- Birim kontrol: `python scripts/tur3_birim_kontrol.py` (K2a–K2g).
