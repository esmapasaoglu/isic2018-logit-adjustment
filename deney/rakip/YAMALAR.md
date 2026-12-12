# YAMALAR — rakip kodu (timm) üzerindeki değişiklikler

**Yama yok.** `rakip/pytorch-image-models` @ `43b549bfe9d680bc94284cfd0b611152d18e97d7` (v1.0.31) olduğu gibi
duruyor (`git status --short` boş, 2026-12-01). Rakip yalnız `import timm` ile kullanılıyor:
`timm.create_model`, `timm.data.create_transform`, `timm.data.resolve_data_config`,
`timm.optim.create_optimizer_v2`, gerekirse `timm.scheduler.CosineLRScheduler`.
Eğitim döngüsü, veri kümesi sınıfı, metrik köprüsü ve varyant kancaları rakibin dışında:
`scripts/rakip_kos.py`.

Denetim: `cd rakip/pytorch-image-models && git rev-parse HEAD && git status --short`
(beklenen: `43b549bf…` ve boş çıktı).
