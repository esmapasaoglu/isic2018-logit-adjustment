# h06-renk-sog (kart: `hipotezler/H06.md`; KOŞULLU)

**Ebeveynden (`h01-la-kayip`) farkı (tek cümle):** eğitim ve değerlendirme dönüşümlerinin en başına (önbellekten okunan 341×256 görüntüye, RRC/squash'tan önce) görüntü-başına deterministik Shades of Gray (p=6) renk sabitliği eklenir; artırma, kayıp (LA τ=1), optimizasyon, 224 px, `onbellek_256`, seed'ler ebeveynle aynı.

- Formül: `e_c = (mean I_c^6)^(1/6)`, `g_c = 1/(√3 · e_c/‖e‖)`, `I'_c = clip(I_c·g_c, 0, 255)` → `rint` → uint8 (gama yok). Tüm-gri görüntüde kimlik; tüm-siyah kanalda kimlik (tanımsız kazanç).
- Kod: `kos.py` → H01 kaybı modül olarak yüklenir → `rakip_kos.ARTIRMALAR["standart_sog"] = Compose([ShadesOfGray(6), artirma_standart])` (import anında) → `main()` içinde `rakip_kos.degerlendirme_donusumu` sarılır (`Compose([ShadesOfGray(6), orijinal])`) → `rakip_kos.main()`. Değerlendirme yaması import anında yapılmaz (aynı süreçteki H04/H05 birim kontrolleri ebeveyn hattını görmeli).
- Komut farkı (ebeveyne göre tek argüman): `--aug standart_sog` (yoksa reddedilir — plasebo koruması). `rakip_config.json:egitim_donusumu` ve `degerlendirme_donusumu` ikisi de `ShadesOfGray(p=6)` ile başlar.
- Sağlık logu (plasebo denetimi): her koşumda 8 val görüntüsünün SoG öncesi/sonrası kanal ortalamaları log'a ve `{RUN_DIR}/sog_meta.json`'a.
- **Koşullu kart:** duman + ön-uçuş `tur2` kuyruğunda; tam aşama (s0–s2) ayrı kuyruk `tur2b` (SIRALAMA tur 2 bütçe kapısı: tur-2 kümülatif ≤ 8.5 GPU-saat ise şef başlatır; ebeveyn H01'den farklılaşırsa koşulmaz → H06b).
- Koşum: `python varyantlar/h06-renk-sog/kos.py <H01 argümanları> --aug standart_sog`
- Birim kontrol: `python scripts/tur2_birim_kontrol.py` (K3a–K3e).
