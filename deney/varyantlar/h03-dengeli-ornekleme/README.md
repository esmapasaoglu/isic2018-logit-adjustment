# h03-dengeli-ornekleme (kart: `hipotezler/H03.md`)

**Ebeveynden farkı (tek cümle):** eğitim DataLoader'ı `shuffle=True` yerine `WeightedRandomSampler(w_i = 1/n_{y_i}, num_samples=len(train), replacement=True, generator=seed'li g)`; kayıp, artırma, iterasyon sayısı ve diğer her şey `baseline` ile aynı.

- Kod: `kos.py` → `rakip_kos.ORNEKLEYICILER["sinif_dengeli"]`, sonra `rakip_kos.main()`. `scripts/rakip_kos.py` ve `rakip/` değiştirilmez.
- Komut farkı: `--sampler sinif_dengeli` (kos.py bu argüman yoksa reddeder).
- Gözlem (davranışı değiştirmez): her epoch'un çekilen sınıf histogramı log'a ve `{RUN_DIR}/ornekleyici_hist.csv`'ye; `{RUN_DIR}/ornekleyici_meta.json`.
- Koşum (WS kökünden):
  ```
  python varyantlar/h03-dengeli-ornekleme/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} \
     --seed <s> --asama 3 --epoch 20 --onbellek <onbellek> --cihaz cuda --workers 2 --sampler sinif_dengeli
  ```
