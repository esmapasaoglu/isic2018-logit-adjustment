# h05-abl-a-onbellek384-img224 — H05 ablasyon (a) önbellek-kontrol kolu (KART DEĞİL; `hipotezler/H05.md` Ablasyon (a), okuma kuralı `hipotezler/SIRALAMA.md` Tur 3 / A(a))

**H01'den (`h01-la-kayip`) farkı (tek cümle):** görüntü önbelleği `onbellek_256` → `onbellek_384` (512×384 kaynak); girdi 224 px (`--img 224`, açıkça), kayıp/artırma/optimizasyon/seed'ler H01 ile aynı. **H05'ten farkı:** yalnız `--img 384 → 224`. Böylece K − H01 = "kaynak ayrıntısı", H05 − K = "çözünürlük" etkisi.

- Kod: `kos.py` → `varyantlar/h05-cozunurluk-384/kos.py` modül olarak yüklenir (o da H01'i yükler: `la_tau1`; buradan yalnız `onbellek_denetle` ve `_bellek_yaz` kullanılır; `H05.main()` çağrılmaz) → denetimler → `rakip_kos.main()`.
- Koruma (`SystemExit`): `--img 224` argv'de açıkça yoksa veya 224 değilse (384 → kol H05'e dönüşür); `--loss la_tau1` yoksa; `aug`/`sampler`/`zamanlayici` H01'den farklıysa; önbellek `kisa_kenar≠384` / `boyut_wh≠[512,384]` / `tamam≠true` ise (256 → kol H01'e dönüşür).
- Ek çıktı: `bellek_meta.json` (`varyant=h05-abl-a-onbellek384-img224`), `kayip_meta.json` (H01).
- Sağlık (geçersizlik, karar değil; `scripts/tur3_ikincil.py` denetler): `rakip_config.json` `img`=224, `onbellek_meta.kisa_kenar`=384 / [512, 384]; split sha256 H01 ile aynı; tam eğitim süre oranı vs H01 0.9–1.6× ve vs H05 < 0.8×; ön-uçuş süre oranı vs `ebeveyn-h05-onucus` ≤ 0.8 (plasebo: H05 hızında koşuyorsa 384 sızmıştır → geçersiz, `-v2`).
- Komut farkı: H01'e göre `--onbellek <onbellek_384>` + `--img 224`; H05'e göre `--img 384 → 224`.
- Koşum:
  ```
  python varyantlar/h05-abl-a-onbellek384-img224/kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> \
     --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2 --loss la_tau1 --img 224
  ```
- Kayıt: leaderboard'da "ablasyon" etiketli; ebeveyn adayı değil, durma kuralına sayılmaz; E1/E2/E3 etiketi `tur3_ikincil.py --ablasyon`.
- Birim kontrol: `python scripts/tur3_birim_kontrol.py` (K3a–K3d).
