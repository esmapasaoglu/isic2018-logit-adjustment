# h01-la-kayip (kart: `hipotezler/H01.md`)

**Ebeveynden farkı (tek cümle):** eğitim kaybı `CE(z, y)` yerine `CE(z + 1·log π, y)` (π = train.csv sınıf frekansı); çıkarımda ham `z` (ek ayar yok), diğer her şey `baseline` ile aynı.

- Kod: `kos.py` → `rakip_kos.KAYIPLAR["la_tau1"]` = `KayipLA(nn.Module)` (`log_pi` buffer), sonra `rakip_kos.main()`. `scripts/rakip_kos.py` ve `rakip/` değiştirilmez.
- Komut farkı (ebeveyne göre tek argüman): `--loss la_tau1` (kos.py bu argüman yoksa reddeder — plasebo koruması).
- Ek çıktı: `{RUN_DIR}/kayip_meta.json` (sınıf sayıları, π, log π, τ).
- Koşum (WS kökünden; kuyrukta `scripts/tur1_kuyruk_olustur.py` üretir):
  ```
  python varyantlar/h01-la-kayip/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} \
     --seed <s> --asama 3 --epoch 20 --onbellek <onbellek> --cihaz cuda --workers 2 --loss la_tau1
  ```
- Birim kontrolleri: `python scripts/tur1_birim_kontrol.py` (kayıp elle hesapla eşleşme; π train.csv'den);
  çıkarımın ham z olduğu: `python scripts/tur1_birim_kontrol.py --h01-run runs/<h01 koşumu>` (ckpt'ten softmax(z) = val_pred).
