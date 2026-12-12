# h07-cosine-lr (kart: `hipotezler/H07.md`)

**Ebeveynden (`h05-cozunurluk-384`) farkı (tek cümle):** öğrenme oranı çizelgesi sabit 1e-4 → ısınmasız cosine (`--zamanlayici cosine`; `rakip_kos.py`'nin mevcut kancası, timm `CosineLRScheduler(t_initial=--epoch, warmup_t=0, lr_min=1e-6)`, her epoch sonunda `step(ep)`); 384 px + `onbellek_384`, LA-kayıp τ=1, artırma, b32, 20 ep, seçim kuralı, seed'ler ebeveynle aynı.

- Kod: `kos.py` → `varyantlar/h05-cozunurluk-384/kos.py` `importlib` ile modül olarak yüklenir (H01 `la_tau1` kaydı + önbellek-384 denetimi + `bellek_meta.json`; kopya yok) → ön-denetim → `H05.main()` (H05'in `--img 384` / `--loss la_tau1` / `aug=standart` / `sampler=yok` / önbellek-384 denetimleri aynen).
- Koruma (koşum başlamadan `SystemExit`): `--zamanlayici cosine` yoksa (plasebo: ebeveyn koşulur); `--isinma-epoch` ≠ 0 ise (ikinci değişken; ablasyon (b) ayrı koşum).
- **Plasebo denetimi (kart yan-etki (1))**: koşum bitince `gecmis.csv` lr sütunu (epoch başındaki lr) `lr_e = lr_min + ½(lr0 − lr_min)(1 + cos(π(e−1)/T))` ile karşılaştırılır (göreli tolerans 5e-3); uymazsa `lr_denetim.json` `uyumsuz` ve koşum **rc≠0** (geçersiz). Beklenen: tam (T=20) ep1 1.000e-04, ep2 9.939e-05, ep10 5.824e-05, ep20 1.609e-06; duman (T=2) ep2 5.050e-05; ön-uçuş (T=3) 1.000e-04 / 7.525e-05 / 2.575e-05.
- Ek çıktı: `{RUN_DIR}/lr_denetim.json`; `bellek_meta.json` (`varyant` alanı `h07-cosine-lr`'ye düzeltilir); `kayip_meta.json` (H01).
- Komut farkı (ebeveyne göre tek argüman): `--zamanlayici cosine`.
- Koşum (WS kökünden; kuyrukta `scripts/tur3_kuyruk_olustur.py` üretir):
  ```
  python varyantlar/h07-cosine-lr/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> \
     --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2 --loss la_tau1 --img 384 --zamanlayici cosine
  ```
- Birim kontrol: `python scripts/tur3_birim_kontrol.py` (K1a–K1e).
