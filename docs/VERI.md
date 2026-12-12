# Veri

## Kaynak ve lisans

| Bileşen | Kaynak | Lisans |
|---|---|---|
| ISIC 2018 Task 3 görüntüleri ve etiketleri (eğitim, doğrulama, test) | [challenge.isic-archive.com](https://challenge.isic-archive.com/data/#2018) | CC BY-NC 4.0 |
| HAM10000 metadata (yaş, cinsiyet, konum) | Harvard Dataverse [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T), sürüm 4.0 | CC BY-NC 4.0 |

Veri bu repoda **yeniden dağıtılmaz**. 11 dosyanın toplamı 3.25 GB'tır.

## İndirme ve doğrulama

```bash
cd deney
python scripts/veri_indir.py --hedef data --baglanti 16
```

Betik resmî adreslerden indirir ve her dosyayı **betikte sabitlenmiş SHA256 özetiyle** doğrular; uyuşmazlıkta çıkış kodu 1 döner. Bütün özetler ve dosya boyutları [`deney/data/data_manifest.md`](../deney/data/data_manifest.md) ve makinece okunur [`data_manifest.json`](../deney/data/data_manifest.json) içindedir.

> ISIC'in eski adresi (`isic-challenge-data.s3.amazonaws.com`) artık yönlendirme sayfası döndürür. Betik, yeni resmî adresi (`isic-archive.s3.amazonaws.com/challenges/2018/`) kullanır.

## Denetim ve bölmeler

```bash
python scripts/veri_denetim.py --veri data                             # bütünlük, sınıf dağılımı, pHash
python scripts/yakin_kopya_dogrula.py --veri data --phash-esik 10      # yakın kopya doğrulaması
python scripts/split_olustur.py --veri data --seed 42 --val-oran 0.15  # lezyon-gruplu bölme
```

| Bölme | Görüntü | Not |
|---|---:|---|
| Eğitim | 8 511 | ISIC 2018 eğitim kümesinin %85'i |
| İç doğrulama | 1 504 | %15, **lezyon-gruplu**: aynı lezyonun görüntüleri aynı bölmede (eğitim ∩ doğrulama lezyon = 0) |
| Resmî doğrulama | 193 | Yalnız sıralama uyumu için |
| Resmî test | 1 512 | Bir kez açıldı; SHA256 `296ef236…e855` |

Bölme dosyaları repodadır ([`deney/data/splits/`](../deney/data/splits)). `split_olustur.py` aynı tohumla bit düzeyinde aynı dosyaları üretir. Sızıntı ve yakın kopya denetimlerinin çıktıları [`deney/data/denetim/`](../deney/data/denetim) altındadır.

## Önbellek

Eğitim hızı için görüntüler kısa kenarı 256 ve 384 piksel olacak biçimde önbelleğe alınır:

```bash
python scripts/onbellek_olustur.py --veri-kok data --splits data/splits --cikti data/onbellek_384 --kisa-kenar 384 --isci 2
python scripts/onbellek_olustur.py --veri-kok data --splits data/splits --cikti data/onbellek_256 --kisa-kenar 256 --isci 2
```

## Metadata kullanımı

Metadata'lı kollar yalnız **yaş, cinsiyet ve konum** sütunlarını okur. Teşhis yöntemi (`dx_type`) ve lezyon kimliği gibi etiketle ilişkili sütunlar okunmaz. Sözlükler ve normalizasyon istatistikleri yalnız eğitim bölmesinden hesaplanır (`deney/varyantlar/h09-*`).
