# h05-cozunurluk-384 (kart: `hipotezler/H05.md`)

**Ebeveynden (`h01-la-kayip`) farkı (tek cümle):** ağın girdi çözünürlüğü 224 → 384 px (`--img 384`; eğitim RRC çıktısı ve değerlendirme squash boyutu), bilgi kaybı olmadan taşımak için görüntü önbelleği aynı betikle kısa kenar 256 → 384 (`onbellek_384`, 512×384); model, kayıp (LA τ=1), artırma, b32, 20 ep, seed'ler ebeveynle aynı.

- Kod: `kos.py` → `varyantlar/h01-la-kayip/kos.py` modül olarak yüklenir (kopya yok) → denetimler → `rakip_kos.main()`. Yeni kayıt/kanca yok (`--img`, `--onbellek` mevcut argümanlar).
- Koruma (koşum başlamadan `SystemExit`): `--img 384` yoksa (plasebo); `--loss la_tau1` yoksa; `--aug`/`--sampler` ebeveynden farklıysa; `--onbellek` yoksa veya `onbellek.json` `kisa_kenar≠384` / `boyut_wh≠[512,384]` / `tamam≠true` ise (256'lık önbellekle 384 = interpolasyon testi, kartın değişkeni değil).
- Ek çıktı: `{RUN_DIR}/bellek_meta.json` (`finally`: tepe `max_memory_allocated/reserved`, GPU adı, OOM bayrağı). `metrics.json:gpu_bellek_max_mb` ve `onbellek_kisa_kenar`=384 rakip_kos'tan.
- Ön koşul (kuyruk dışı, kuyruktan önce; `onbellek_olustur.py` değiştirilmeden):
  ```
  python scripts/onbellek_olustur.py --veri-kok <veri> --splits data/splits --cikti <...>/onbellek_384 --kisa-kenar 384 --isci 2
  ```
  `split_sha256` 256'lık önbellekle aynı olmalı (birim kontrol K2d; Colab betiği iki `onbellek.json`'u yan yana günlüğe ve `sonuclar/onbellek-tur2/`'ye yazar). Önbellek Drive'a senkronlanmaz (~6 GB).
- Komut farkı (ebeveyne göre): `--onbellek <onbellek_384>` + `--img 384`. OOM'da batch küçültülmez (kart: teknik ÖLDÜR / H05b). İzinli tek teknik sapma: yalnız değerlendirmede OOM → `--eval-batch 64` (günlüğe).
- Koşum: `python varyantlar/h05-cozunurluk-384/kos.py <H01 argümanları; --onbellek .../onbellek_384> --img 384`
- Birim kontrol: `python scripts/tur2_birim_kontrol.py --onbellek-384 <...>/onbellek_384` (K2a–K2e).
