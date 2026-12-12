# h08b-geometrik-ra-224 — H08b yalnız-geometrik RandAugment (m9) 224 px (`hipotezler/H08b.md`; koşullu kart)

**Ebeveynden (K = `h05-abl-a-onbellek384-img224`) farkı (tek cümle):** eğitim hattına flip'lerden sonra, ColorJitter'dan önce H08'in yalnız-geometrik RandAugment'i (Rotate/ShearX/ShearY/TranslateXRel/TranslateYRel, n=2, m=9, mstd 0.5, p=0.5; `translate_const`=100 @224) eklenir (`--aug geo_randaug_m9`); başka her şey K ile aynı.

- Kod: `kos.py` → `varyantlar/h08-geometrik-ra/kos.py`'den yalnız `artirma_geo_randaug_m9` (import anında `R.ARTIRMALAR` kaydı); K ve H08'in `main()`'leri çağrılmaz; K denetimleri sarmalayıcıda yeniden yazılı (`--img 224` açık, `la_tau1`, sampler/zamanlayıcı/ısınma/rrc K ile aynı, önbellek 384 / [512, 384]) + `--aug geo_randaug_m9` zorunlu + `translate_const == 100`.
- Ek çıktılar: `artirma_meta.json` (RA yapılandırması; `varyant` düzeltilmiş), `bellek_meta.json`, `kayip_meta.json`.
- Süre kapısı (kart): ön-uçuş `epoch_sure_ort_sn` > **2.0 ×** `ebeveyn-k-onucus` → ÖLDÜR (bütçe). Tam aşama yalnız SIRALAMA Tur 4 bütçe kapısı geçerse (`tur4c`).
- Yedek modda (ebeveyn H05) **koşulmaz**.
- Koşum: `python varyantlar/h08b-geometrik-ra-224/kos.py <K argümanları aynen> --aug geo_randaug_m9`
- Birim kontrol: `python scripts/tur4_birim_kontrol.py` (K3a–K3f).
