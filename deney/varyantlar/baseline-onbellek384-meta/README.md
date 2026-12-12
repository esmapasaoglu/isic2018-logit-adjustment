# baseline-onbellek384-meta — METADATA'LI ADALET KOLU (K5 ablasyonu; `hipotezler/H09.md` Ablasyon (a); M3; KART DEĞİL, karar üretmez)

**Ebeveynden (B384 = `baseline-onbellek384`) farkı (tek cümle):** rakip baseline'a (düz CE, `--img 224`, `onbellek_384`) H09'un yaş/cinsiyet/konum metadata dalı (2 × [Linear 256 → BN1d → ReLU → Dropout 0.4], eğitimde grup başına p=0.1 eksik maskesi) ve `Linear(1280 + 256, 7)` başı eklenir; kayıp, optimizer, artırma, epoch ve seçim kuralı `scripts/rakip_kos.py` varsayılanlarıdır.

- Rol: `sonuclar/k5-protokol.md` **P2** (H09@K vs B384-meta) referans kolu — "çok-modlu adil kıyas".
- Kod: `kos.py` → `varyantlar/h09-metadata-fuzyon/kos.py` **modül olarak** yüklenir (kodlayıcı, `yamalar`, `meta_config_yaz`, GEÇERSİZ korumaları, `maskeli_degerlendirme` aynen), ebeveyn olarak `rakip_kos.main(argv)` çağrılır. H09 kos.py doğrudan kullanılamaz: `--img 224`'te K sarmalayıcısını çağırır ve o `--loss la_tau1` zorunlu kılar.
- Korumalar: `--loss ce` ve `--img 224` açıkça; diğer bütün eğitim argümanları rakip varsayılanı (aksi SystemExit); `R.KAYIPLAR['ce'] is R.kayip_ce`; onbellek 384; param 4 089 987 beklenir (B384 4 016 515 + 73 472).
- Tek-fark kanıtı: `python scripts/k5_birim_kontrol.py` (K2a–K2f).
- Koşum: `python varyantlar/baseline-onbellek384-meta/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2 --loss ce --img 224`
- Seed'ler 0,1,2 (B384 `20261203-080234/082524/084813` ile eşleştirilmiş). Kuyruk: `kuyruk/k5a.jsonl` (duman → ön-uçuş [ref `ebeveyn-b384-onucus`] → tam).
