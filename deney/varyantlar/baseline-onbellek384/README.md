# baseline-onbellek384 — ADALET KOLU (M3; KART DEĞİL, karar üretmez; `hipotezler/SIRALAMA.md` Tur 4 "Adalet kolu")

**Rakip baseline'dan farkı (tek cümle):** görüntü önbelleği `onbellek_256` → `onbellek_384` (512×384 kaynak); komut `scripts/rakip_kos.py` baseline komutu **aynen** (düz CE, sampler yok, standart artırma, `--img 224` varsayılanı, b32, Adam 1e-4 sabit, 20 ep, RRC 0.08–1.0 / flip / CJ 0.2).

- **Sarmalayıcı yok, kod yok** (SIRALAMA: "rakip koduna ve `rakip_kos.py`'ye dokunulmaz; yalnız önbellek argümanı ve varyant adı farklı"). Bu klasör yalnız bu README'yi içerir.
- Koşum: `python scripts/rakip_kos.py --veri-kok <veri> --splits data/splits --run-dir {RUN_DIR} --seed <s> --asama 3 --epoch 20 --onbellek <onbellek_384> --cihaz cuda --workers 2`
- Seed'ler 0,1,2 (baseline 20261201-133702 / -135513 / -141326 ile eşleştirilmiş); s3,s4 yalnız bütçe kapısıyla (`tur4c`, C + 0.71 ≤ 8.0) ya da K5'te. Duman (1 seed) → doğrudan aşama 3 (ön-uçuş yok).
- Sağlık (geçersizlik): `rakip_config.json` `img` 224, `loss` ce, `onbellek_meta.kisa_kenar` 384 / [512, 384]; dönüşüm dizgeleri baseline ile bit-bit aynı; split sha256 aynı; tam süre oranı vs baseline 1 081 s ∈ [1.0, 1.4]; val_bacc ∈ [0.62, 0.80] (0.80–0.84 SARI; > 0.84 KIRMIZI; < 0.62 hata) — `scripts/tur4_ikincil.py --bolum adalet`.
- Okuma (R1/R2/R3, Δ_ö,rakip, Δ_LA@384, ΔLA_ref384): `scripts/tur4_ikincil.py --bolum adalet`. Leaderboard'da "adalet" etiketli; ebeveyn adayı değil; durma kuralına sayılmaz.
