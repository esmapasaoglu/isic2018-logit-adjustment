# `deney/` — deney çalışma alanı

Deneyin yürütüldüğü hâliyle çalışma alanı. Bütün betikler bu klasörden (`--kok .`) çalışır; yollar buna göredir. Adım adım kullanım için [docs/TEKRAR-URETIM.md](../docs/TEKRAR-URETIM.md) belgesine bakın.

| Klasör | İçerik | Önemli dosyalar |
|---|---|---|
| [`scripts/`](scripts) | Veri, eğitim, test ve analiz betikleri | `veri_indir.py`, `split_olustur.py`, `onbellek_olustur.py`, `rakip_kos.py`, `k5_test_degerlendir.py`, `k5_test_analiz.py`, `makale_*.py` |
| [`varyantlar/`](varyantlar) | Her hipotez kolunun eğitim kodu; rakip betiğini çağırır, rakip koduna dokunmaz | `h01-la-kayip/`, `h05-abl-a-onbellek384-img224/` (K), `h09-metadata-fuzyon/` (H09@K) |
| [`hipotezler/`](hipotezler) | Ön-kayıtlı hipotez kartları ve tur sıralaması | `H01.md` … `H10.md`, `SIRALAMA.md` |
| [`kuyruk/`](kuyruk) | Koşum kuyrukları ve ön-kayıtlı aşama beklentileri | `<tur>.jsonl`, `<tur>.beklenti.json` |
| [`runs/`](runs) | 143 koşumun yapılandırması, metrikleri, eğitim geçmişi ve tahminleri | `<id>/config.json`, `metrics.json`, `gecmis.csv`, `*_pred.csv`, `.done` |
| [`sonuclar/`](sonuclar) | Leaderboard, replikasyon, hata analizi, K5 protokolü, test analizi, karar | `k5-protokol.md`, `k5-test-karsilastirma.csv`, `karar.md`, `leaderboard*.md` |
| [`data/`](data) | Veri manifesti, bölmeler, sızıntı ve yakın kopya denetimi (görüntüler hariç) | `data_manifest.md`, `splits/`, `denetim/` |
| [`rakip/`](rakip) | Rakip kurulum notları ve timm alt modülü (commit `43b549b`) | `KURULUM.md`, `YAMALAR.md` |
| [`env/`](env) | Ortam kilitleri ve raporları | `requirements-colab.lock`, `ortam-colab.md` |
| [`colab/`](colab) | Her kuyruğu Colab'da başlatan özgün betikler | `k3`, `tur1`–`tur4`, `k5a`, `k5t` başlatıcıları |
| [`gunluk/`](gunluk) | Deney günlüğü: turlar, arızalar, VM kayıpları, GPU bütçesi | `deney-gunlugu.md` |

## Koşum adlandırması

`runs/<YYYYMMDD-HHMMSS>_<varyant>_s<tohum>/`. Test koşumları `<varyant>-test_s<tohum>` biçimindedir; yalnız bunlar `test_` anahtarı taşır (hijyen kuralı R6). Model ağırlıkları (`ckpt/best.pt`) git'te tutulmaz; test kollarına ait olanlar [v1.0.0 Release](https://github.com/esmapasaoglu/isic2018-logit-adjustment/releases/tag/v1.0.0) ekindedir.

## Kol adları

| Makaledeki ad | Varyant klasörü |
|---|---|
| baseline256 | `baseline` (rakip, `scripts/rakip_kos.py`) |
| B384 | `baseline-onbellek384` |
| B384-meta | `baseline-onbellek384-meta` |
| H01 | `h01-la-kayip` |
| H05 | `h05-cozunurluk-384` |
| **K** | `h05-abl-a-onbellek384-img224` |
| H09-384 | `h09-metadata-fuzyon-384` |
| **H09@K** | `h09-metadata-fuzyon` |
