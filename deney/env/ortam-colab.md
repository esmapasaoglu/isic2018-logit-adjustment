# Ortam Raporu — Google Colab (hedef D)
*2026-12-01 16:02 (yerel saat) · şef tarafından Colab hücresinde ölçüldü (nvidia-smi + torch), tarayıcıdan okundu*

**KARAR:** `0` — GPU kullanılabilir (torch.cuda.is_available() = True)

| Alan | Değer |
|---|---|
| Plan | Colab Pro |
| Hızlandırıcı | **Tesla T4, 15360 MiB**, sürücü 580.82.07 |
| Python | 3.13.16 (Colab çalışma zamanı "En yeni (önerilen)") |
| torch | 2.14.1+cu130 · CUDA 13.0 · kullanılabilir: True |
| CPU | 2 çekirdek (nproc) — veri yükleme darboğazı riski |
| RAM | 12 GB |
| Disk (/content) | 236 GB |
| Veri indirme | ISIC S3 → /content/isic34/data ≈ 90–104 MiB/s |

Notlar:
- L4 seçildi ancak ~4 dk ayrılamadı; T4'e geçildi. **Tüm baseline ve varyant koşumları T4'te** koşulur (donanım sınıfı sabit; hesaplama-hedefi.md §5). Başka GPU'ya geçilirse baseline yeniden koşulur.
- Yalnız 2 CPU çekirdeği: 600×450 JPEG çözme eğitimi yavaşlatabilir → önerilen: görüntüleri bir kez kısa kenarı 256 px'e (veya modelin girişinin ~1.15 katına) yeniden boyutlayıp yerel diske önbelleklemek; bu ön işlem baseline ve tüm varyantlar için aynıdır ve KURULUM.md'ye yazılır.
