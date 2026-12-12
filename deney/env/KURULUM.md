# KURULUM — 3.4 ISIC 2018 dengesizlik

## Yerel veri ortamı (K2, veri-hazirlayici, 2026-12-01)

Amaç: yalnız veri indirme / hash / sızıntı denetimi / split üretimi. Eğitim koşumları Colab'dadır
(`env/ortam-colab.md`). Sistem Python'una paket kurulmadı; ayrı venv kullanıldı.

| Alan | Değer |
|---|---|
| Makine | Windows 11 Pro (yerel), Git Bash |
| Taban yorumlayıcı | Python 3.12.10 (Microsoft Store) — yalnız `venv` oluşturmak için |
| Sanal ortam | `WS/env/.venv-veri` |

Kurulum komutları (WS kökünden):

```bash
python -m venv env/.venv-veri
env/.venv-veri/Scripts/python.exe -m pip install --upgrade pip
env/.venv-veri/Scripts/python.exe -m pip install requests pandas pillow scikit-learn imagehash tqdm
# Windows Uygulama Denetimi (Smart App Control) pandas 3.1.2'nin pandas_datetime DLL'ini engelledi
# ("Uygulama Denetimi ilkesi bu dosyayı engelledi") -> pandas 2.3.x'e sabitlendi:
env/.venv-veri/Scripts/python.exe -m pip install "pandas==2.3.*"
```

Kullanılan sürümler (`pip freeze`, 2026-12-01): requests 2.34.2, pandas 2.3.3, numpy 2.5.5,
pillow 13.0.0, scikit-learn 1.9.1, scipy 1.18.1, ImageHash 4.3.2, PyWavelets 1.10.0
(PyWavelets `_cwt` DLL'i de Uygulama Denetimi'nce engelleniyor; yalnız `imagehash.whash`'ı
etkiler, pHash/dHash etkilenmez — denetimde whash kullanılmadı).

Çalıştırma (WS kökünden; `-I` izole mod, betikler stdout'u kendileri UTF-8'e çevirir):

```bash
env/.venv-veri/Scripts/python.exe -I scripts/veri_indir.py --hedef data --baglanti 16
env/.venv-veri/Scripts/python.exe -I scripts/veri_denetim.py --veri data
env/.venv-veri/Scripts/python.exe -I scripts/yakin_kopya_dogrula.py --veri data --phash-esik 10
env/.venv-veri/Scripts/python.exe -I scripts/split_olustur.py --veri data --seed 42 --val-oran 0.15
```

Colab'da aynı betikler: `python veri_indir.py --hedef /content/data` (yalnız `requests` gerekir;
SHA256'lar betikte sabit, uyuşmazlıkta çıkış kodu 1). Split CSV'leri yeniden üretilmez —
`data/splits/*.csv` Colab'a kopyalanır ve `data/splits/isic2018_seed42.json` içindeki sha256 ile doğrulanır.

## Rakip ortamı (K3, rakip-kurucu, 2026-12-01)

Ayrıntılar `rakip/KURULUM.md`'de. Yerel CPU duman venv'i `C:/Users/1esma/.venvs/isic34-rakip` konumunda
(Python 3.12.10, torch 2.15.0+cpu, timm 1.0.31 pinli klondan). Venv WS altında değil, çünkü torch başlık
dosyaları Windows MAX_PATH sınırını aşıyor. Kilit dosyası `env/requirements.lock`. Colab'da torch ön-kurulu
2.14.1+cu130 kullanılır, üstüne yalnız `timm==1.0.31` kurulur → `env/requirements-colab.lock`.
Görüntü önbelleği (`scripts/onbellek_olustur.py`, kısa kenar 256, uint8 memmap) baseline ve bütün varyantlarda
ortak: yerelde `data/onbellek_256`, Colab'da `/content/isic34/data/onbellek_256`.
