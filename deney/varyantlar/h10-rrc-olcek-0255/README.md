# h10-rrc-olcek-0255 — H10 RandomResizedCrop alt ölçeği 0.08 → 0.255 (`hipotezler/H10.md`)

**Ebeveynden (K = `h05-abl-a-onbellek384-img224`) farkı (tek cümle):** eğitim RRC alan ölçeğinin alt sınırı 0.08 → 0.255 (`--rrc-olcek 0.255,1.0`, `rakip_kos.py`'nin mevcut kancası); başka her şey K ile aynı.

- Kod: `kos.py` → K sarmalayıcısı modül olarak yüklenir ve **K'nin `main()`'i çağrılır** (denetimler aynen). Ek koruma: argv'de `--rrc-olcek 0.255,1.0` yoksa/farklıysa SystemExit (plasebo); eğitim dönüşümü dizgesinde `scale=(0.255, 1.0)` yoksa koşum durur. Yeni kanca/kod yok.
- 0.255 = 224² / (512·384): 384 önbellekte kare kırpmanın 224'e büyütülmeye başladığı alan oranı (val'de ayarlanmadı).
- Ek çıktı: `bellek_meta.json` (`varyant=h10-rrc-olcek-0255`), `kayip_meta.json` (H01).
- Yedek modda (ebeveyn H05) **koşulmaz** (kart: askıya alınır).
- Koşum: `python varyantlar/h10-rrc-olcek-0255/kos.py <K argümanları aynen> --rrc-olcek 0.255,1.0`
- Birim kontrol: `python scripts/tur4_birim_kontrol.py` (K2a–K2d).
