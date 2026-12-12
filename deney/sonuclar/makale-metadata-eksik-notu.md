# Metadata yaş-eksik sayısı — teyit notu

**KESIF — sonradan, on-kayitsiz, karar uretmez** · `scripts/makale_metadata_eksik.py` (makale için sonradan eklendi — deney-gelistirici) · split sha256 `isic2018_seed42.json` ile eşleşiyor · test.csv okunmadı.

Doğru sayı **40**'tır: deneyde kullanılan `data/splits/train.csv` (8511 satır; sha256 manifestle eşleşiyor) `age` sütununda tam 40 boş hücre içerir ve H09 kodlayıcısı (`MetaKodlayici`, eksik kümesi `"", "unknown", "nan", "none"`, `kos.py:62,93-105`) bu dosyada aynı 40 satırı eksik sayar (`n_train_yas_eksik` = 40; üç metadata kolunun kaynak `meta_config.json`'larıyla birebir aynı). İç val'de boş yaş 17'dir (kodlayıcı 17; oran 0.0113 = `meta_config.val_yas_eksik_orani`). Train + val = 57, HAM10000 metadata'sındaki toplam 57 eksik yaşla tutarlıdır; `data/data_manifest.md`:126'deki "train 48 / val 9" ifadesi de toplamı 57 verir ama eksikleri train/val arasında yanlış paylaştırır ve split CSV'lerinden yeniden üretilemez (`data_manifest.json`'da karşılığı yok) — metin hatası olarak düzeltilmelidir. Ayrıca train'de `age = 0` olan 39 satır vardır (val'de 0); bunlar eksik sayılmaz, kodlayıcının train istatistikleriyle (ort. 51.957, std 17.034, ddof = 0) z = -3.05 olarak kodlanır (sınıf: NV 30, BKL 5, VASC 4; kaynak: vidir_modern 39; 21 lezyon). Makalede: "train'de yaş 40 görüntüde eksik (eksik göstergesiyle kodlandı); 39 görüntüde yaş 0 olarak kayıtlı ve olduğu gibi kullanıldı" ifadesi kullanılmalıdır.

| bölüm | n | boş `age` hücresi | kodlayıcı eksik | `age = 0` |
|---|---:|---:|---:|---:|
| train | 8511 | 40 | 40 | 39 |
| val | 1504 | 17 | 17 | 0 |
