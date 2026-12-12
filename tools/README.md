# `tools/` — koşum ve doğrulama araçları

Deneyden bağımsız, genel amaçlı araçlar. `deney/` klasöründen `python ../tools/<araç>.py --kok . …` biçiminde çağrılır.

| Araç | Görev |
|---|---|
| `kosum.py` | Tek koşum sarmalayıcısı: yapılandırma, ortam ve sonuç damgası (`.done`), zaman sınırı, ilerleme denetimi, NaN kesme |
| `kuyruk.py` | Koşum kuyruğu: `kuyruk/<ad>.jsonl` satırlarını sırayla `kosum.py` ile koşar; `--kademeli` ile duman → ön-uçuş → tam aşamalarında beklenti tutmazsa durur |
| `beklenti_kontrol.py` | Aşama sonuçlarını, koşumdan önce yazılmış `kuyruk/<ad>.beklenti.json` dosyasıyla karşılaştırır |
| `replikasyon_kapisi.py` | Rakip replikasyonunu literatür aralığına göre YEŞİL / SARI / KIRMIZI olarak sınıflar |
| `leaderboard.py` | Damgalı koşumlardan leaderboard üretir (`--metrik val_bacc`) |
| `ortam_raporu.py` | Donanım ve yazılım ortamı raporu |
| `sonuc_dogrula.py` | Yeniden üretilen K5 test istatistiklerini kayıtlı sonuçlarla karşılaştırır (CI'da kullanılır) |

Her aracın ayrıntılı kullanımı dosyanın başındaki açıklamadadır (`python <araç>.py --help`).
