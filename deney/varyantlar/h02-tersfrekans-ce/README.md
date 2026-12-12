# h02-tersfrekans-ce (kart: `hipotezler/H02.md`)

**Ebeveynden farkı (tek cümle):** `nn.CrossEntropyLoss()` yerine `nn.CrossEntropyLoss(weight=w)`, `w_c = N/(K·n_c)` (train.csv sayımları, k=1, reduction=mean); diğer her şey `baseline` ile aynı.

- Kod: `kos.py` → `rakip_kos.KAYIPLAR["ce_tersfrekans"]`, sonra `rakip_kos.main()`. `scripts/rakip_kos.py` ve `rakip/` değiştirilmez.
- Komut farkı: `--loss ce_tersfrekans` (kos.py bu argüman yoksa reddeder).
- Tam veri ağırlıkları (train.csv, 8 511): `agirliklar.json` (birim kontrol betiği yazar). Her koşum ayrıca `{RUN_DIR}/kayip_meta.json` yazar.
- Koşum (WS kökünden):
  ```
  python varyantlar/h02-tersfrekans-ce/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} \
     --seed <s> --asama 3 --epoch 20 --onbellek <onbellek> --cihaz cuda --workers 2 --loss ce_tersfrekans
  ```
