#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos.py — K3 rakip (baseline) egitim + degerlendirme sarmalayicisi ve METRIK KOPRUSU.

Rakip: timm v1.0.31 (@43b549bfe9d680bc94284cfd0b611152d18e97d7) ImageNet on-egitimli
`efficientnet_b0.ra_in1k`, 224 px, duz CrossEntropy (sinif agirligi YOK, dengeli ornekleme YOK).
Model, optimizer, artirma ve on-isleme timm'in kendi fabrikalarindan gelir
(timm.create_model, timm.optim.create_optimizer_v2, timm.data.create_transform); rakip kodu
(rakip/pytorch-image-models) DEGISTIRILMEZ — bu betik onu yalniz import eder.

Protokol (ayrinti ve sapmalar: rakip/KURULUM.md "Protokol farklari"):
  Karabiyik ve ark. 2026 (Sensors 26:7198) Tab.4 EfficientNet-B0 standart bas: Adam, sabit lr 1e-4,
  batch 32, 20 epoch, yatay+dikey cevirme, renk titresimi (parlaklik/kontrast/doygunluk 0.2), 224x224.
  Kullanici/sef karari: RandomResizedCrop (timm varsayilan olcek 0.08-1.0), AMP (GPU'da), model secimi
  = val (data/splits/val.csv) balanced accuracy'si en yuksek epoch.

Ciktilar ({RUN_DIR} altinda):
  metrics.json         duz sozluk (deney-sozlesmesi "Standart kosum sozlesmesi"): val_bacc (ANA), ...
  progress.json        {"adim","epoch","iter","loss","train_loss","val_bacc",...} (kosum.py --kural icin)
  val_pred.csv         en iyi epoch'un val tahminleri: image_id, gercek, tahmin, p_MEL..p_VASC (K3.5)
  resmi_val_pred.csv   ayni bicim, resmi ISIC 2018 Validation (193; ikincil rapor, secimde KULLANILMAZ)
  gecmis.csv           epoch bazinda egitim/val egrisi
  rakip_config.json    tum argumanlar, surumler, split hash'leri, cihaz
  ckpt/best.pt         en iyi epoch agirliklari (K5 kilitli degerlendirmesi icin; .gitignore'da)

Kilit: bu betik yalniz train.csv, val.csv, resmi_val.csv okur. Kilitli bolum K5'e kadar okunmaz.
TODO(K5): kilitli bolum degerlendirmesi ayri bir bayrakla ve ayri bir dosyaya
({RUN_DIR}/test_kilitli.json) yazilacak; metrics.json'a ASLA girmeyecek. Simdilik UYGULANMADI.

Varyant kancalari (varsayilan = baseline; K4'te deney-gelistirici genisletir, baseline'i degistirmez):
  --loss ce · --sampler yok · --aug standart · --metadata yok
  Yeni secenek eklemek icin KAYIPLAR / ORNEKLEYICILER / ARTIRMALAR sozluklerine fonksiyon eklenir.

Ornek (WS kokunden; kosum.py ile):
  python SK/kosum.py --kok WS --varyant baseline --seed 0 --asama 3 --gpu-zorunlu -- \
     python scripts/rakip_kos.py --veri-kok /content/isic_data/isic2018 --splits data/splits \
        --run-dir {RUN_DIR} --seed 0 --asama 3
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

SINIFLAR = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]  # label_idx sirasi (resmi GT sutun sirasi)
BEKLENEN_TIMM = "1.0.31"
BEKLENEN_TIMM_COMMIT = "43b549bfe9d680bc94284cfd0b611152d18e97d7"

# Asama on-ayarlari: yalniz --epoch / --max-ornek / --max-val verilmediyse uygulanir.
ASAMA_ONAYAR = {
    1: {"epoch": 2, "max_ornek": 700, "max_val": 350},   # DUMAN: alt kume, kod yolu
    2: {"epoch": 3, "max_ornek": None, "max_val": None},  # ON-UCUS: tam veri, kisaltilmis epoch
    3: {"epoch": 20, "max_ornek": None, "max_val": None}, # TAM: Karabiyik 2026 Tab.4 epoch sayisi
}
TAM_EPOCH = 20


# ───────────────────────── yardimcilar ─────────────────────────
def simdi():
    return datetime.now().isoformat(timespec="seconds")


def atomik_json(yol: Path, veri: dict):
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def sha256(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tohumla(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_tohum(worker_id: int):
    """DataLoader isci tohumu: torch her isciye base_seed+worker_id verir; numpy/random'u ondan tureyiz."""
    import numpy as np
    import torch
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed(s)
    random.seed(s)


# ───────────────────────── veri ─────────────────────────
class LezyonVeri:
    """CSV satirlari → (goruntu tensoru, label_idx). `yol` sutunu veri-kok'e goreli."""

    def __init__(self, satirlar, veri_kok: Path, donusum):
        self.satirlar = satirlar
        self.veri_kok = Path(veri_kok)
        self.donusum = donusum

    def __len__(self):
        return len(self.satirlar)

    def __getitem__(self, i):
        from PIL import Image
        r = self.satirlar[i]
        with Image.open(self.veri_kok / r["yol"]) as im:
            im = im.convert("RGB")
            x = self.donusum(im)
        return x, int(r["label_idx"])


class LezyonVeriOnbellek:
    """onbellek_olustur.py ciktisindan (uint8 memmap) okur; JPEG cozumu yok. Memmap her islemde
    (DataLoader iscisi) tembel acilir."""

    def __init__(self, satirlar, onbellek: Path, donusum):
        self.satirlar = satirlar
        self.onbellek = Path(onbellek)
        self.donusum = donusum
        with open(self.onbellek / "indeks.csv", encoding="utf-8", newline="") as f:
            idx = {r["image_id"]: int(r["satir"]) for r in csv.DictReader(f)}
        eksik = [r["image_id"] for r in satirlar if r["image_id"] not in idx]
        if eksik:
            raise SystemExit(f"HATA: onbellekte olmayan {len(eksik)} goruntu (ornek {eksik[:3]}) — "
                             f"onbellek_olustur.py'yi yeniden kos")
        self.satir_no = [idx[r["image_id"]] for r in satirlar]
        self._arr = None

    def __len__(self):
        return len(self.satirlar)

    def __getitem__(self, i):
        import numpy as np
        from PIL import Image
        if self._arr is None:
            self._arr = np.load(self.onbellek / "goruntuler_u8.npy", mmap_mode="r")
        im = Image.fromarray(np.array(self._arr[self.satir_no[i]]))
        return self.donusum(im), int(self.satirlar[i]["label_idx"])

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_arr"] = None  # memmap iscilere kopyalanmaz
        return d


def onbellek_meta(onbellek: Path, beklenen_hash: dict | None):
    mj = Path(onbellek) / "onbellek.json"
    if not mj.exists():
        raise SystemExit(f"HATA: onbellek meta yok: {mj} (scripts/onbellek_olustur.py)")
    m = json.loads(mj.read_text(encoding="utf-8"))
    if not m.get("tamam"):
        raise SystemExit(f"HATA: onbellek yarim: {mj}")
    if beklenen_hash:
        for k, v in m.get("split_sha256", {}).items():
            if beklenen_hash.get(k) != v:
                raise SystemExit(f"HATA: onbellek {k} hash'i guncel split ile uyusmuyor — onbellegi yeniden uret")
    return m


def split_oku(splits: Path, ad: str, beklenen_hash: dict | None):
    # Guvenlik: kilitli bolum adinda dosya bu betikte acilmaz.
    if "test" in ad.lower():
        raise SystemExit(f"KILIT: '{ad}' bu betikte okunamaz (K5'e kadar kilitli).")
    yol = splits / f"{ad}.csv"
    if not yol.exists():
        raise SystemExit(f"HATA: split dosyasi yok: {yol}")
    if beklenen_hash is not None:
        h = sha256(yol)
        bek = beklenen_hash.get(f"{ad}.csv")
        if bek and h != bek:
            raise SystemExit(f"HATA: {yol} sha256 {h} != split json {bek} (split degismis!)")
    with open(yol, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    for r in satirlar:
        if SINIFLAR[int(r["label_idx"])] != r["label"]:
            raise SystemExit(f"HATA: {ad}: label/label_idx tutarsiz: {r['image_id']}")
    return satirlar


def tabakali_alt_kume(satirlar, n: int, tohum: int = 12345, sinif_min: int = 5):
    """Duman icin sinif-tabakali alt kume; her siniftan en az sinif_min (varsa). Sabit tohum →
    farkli egitim seed'lerinde ayni alt kume (eslestirilmis duman)."""
    import numpy as np
    if n is None or n >= len(satirlar):
        return satirlar
    rs = np.random.RandomState(tohum)
    gruplar = {}
    for i, r in enumerate(satirlar):
        gruplar.setdefault(int(r["label_idx"]), []).append(i)
    secim = []
    N = len(satirlar)
    for k, idx in sorted(gruplar.items()):
        m = max(min(sinif_min, len(idx)), int(round(n * len(idx) / N)))
        m = min(m, len(idx))
        secim += list(rs.choice(idx, size=m, replace=False))
    secim = sorted(secim)
    return [satirlar[i] for i in secim]


# ───────────────────────── varyant kancalari ─────────────────────────
def kayip_ce(args, sinif_sayilari):
    import torch.nn as nn
    return nn.CrossEntropyLoss()  # duz CE: agirlik yok, label smoothing yok


KAYIPLAR = {"ce": kayip_ce}


def ornekleyici_yok(args, satirlar, generator):
    return None  # DataLoader(shuffle=True)


ORNEKLEYICILER = {"yok": ornekleyici_yok}


def artirma_standart(args, data_cfg):
    """timm standart pipeline: RRC (timm varsayilan olcek/oran) + yatay/dikey cevirme + renk titresimi."""
    from timm.data import create_transform
    olcek = tuple(float(x) for x in args.rrc_olcek.split(","))
    return create_transform(
        input_size=args.img, is_training=True, scale=olcek, ratio=(3. / 4., 4. / 3.),
        hflip=args.hflip, vflip=args.vflip, color_jitter=args.renk_titresim, auto_augment=None,
        interpolation=data_cfg["interpolation"], mean=data_cfg["mean"], std=data_cfg["std"], re_prob=0.0)


ARTIRMALAR = {"standart": artirma_standart}


def degerlendirme_donusumu(args, data_cfg):
    """Karabiyik 2026: degerlendirmede yalniz yeniden boyutlandirma (224x224, en-boy korunmaz) + normalizasyon.
    timm karsiligi: crop_mode='squash', crop_pct=1.0 (goruntu kaybi yok)."""
    from timm.data import create_transform
    return create_transform(input_size=args.img, is_training=False, crop_pct=1.0, crop_mode="squash",
                            interpolation=data_cfg["interpolation"], mean=data_cfg["mean"], std=data_cfg["std"])


# ───────────────────────── metrikler ─────────────────────────
def metrikler(y, p):
    """y: (N,) int, p: (N,7) olasilik. Resmi ISIC 2018 T3 metrigi: argmax → balanced accuracy."""
    import numpy as np
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, recall_score,
                                 roc_auc_score)
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    tah = p.argmax(1)
    var = sorted(set(y.tolist()))
    m = {
        "bacc": float(balanced_accuracy_score(y, tah)),
        "acc": float(accuracy_score(y, tah)),
        "f1_makro": float(f1_score(y, tah, labels=var, average="macro", zero_division=0)),
    }
    rec = recall_score(y, tah, labels=list(range(len(SINIFLAR))), average=None, zero_division=0)
    m["recall"] = {SINIFLAR[k]: (float(rec[k]) if k in var else float("nan")) for k in range(len(SINIFLAR))}
    auc = {}
    for k in range(len(SINIFLAR)):
        pos = (y == k)
        if 0 < pos.sum() < len(y):
            auc[SINIFLAR[k]] = float(roc_auc_score(pos.astype(int), p[:, k]))
        else:
            auc[SINIFLAR[k]] = float("nan")
    gecerli = [v for v in auc.values() if not math.isnan(v)]
    m["auc"] = auc
    m["auc_makro"] = float(np.mean(gecerli)) if gecerli else float("nan")
    m["nll"] = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
    # ECE (15 kutu, en yuksek olasilik)
    guven = p.max(1)
    dogru = (tah == y).astype(np.float64)
    kenar = np.linspace(0, 1, 16)
    ece = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        s = (guven > a) & (guven <= b)
        if s.any():
            ece += s.mean() * abs(dogru[s].mean() - guven[s].mean())
    m["ece"] = float(ece)
    m["tahmin"] = tah
    return m


def tahmin_et(model, yukleyici, cihaz, amp):
    import torch
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for x, y in yukleyici:
            x = x.to(cihaz, non_blocking=True)
            if cihaz.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=cihaz.type, dtype=torch.float16, enabled=amp):
                logit = model(x)
            ps.append(torch.softmax(logit.float(), dim=1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def tahmin_csv(yol: Path, satirlar, y, p, tah):
    with open(yol, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "gercek", "tahmin", "gercek_idx", "tahmin_idx"] + [f"p_{c}" for c in SINIFLAR])
        for r, yy, pp, tt in zip(satirlar, y, p, tah):
            w.writerow([r["image_id"], SINIFLAR[int(yy)], SINIFLAR[int(tt)], int(yy), int(tt)]
                       + [f"{v:.6f}" for v in pp])


# ───────────────────────── ana akis ─────────────────────────
def arguman_ayristir(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri-kok", default="data/isic2018", help="acilmis ISIC 2018 koku (CSV 'yol' sutunu buna goreli)")
    p.add_argument("--splits", default="data/splits", help="train/val/resmi_val CSV'leri + isic2018_seed42.json")
    p.add_argument("--onbellek", default=None,
                   help="onbellek_olustur.py cikti klasoru (uint8 memmap); verilmezse JPEG'ler dogrudan okunur")
    p.add_argument("--run-dir", default=os.environ.get("RUN_DIR"), help="cikti klasoru ({RUN_DIR})")
    p.add_argument("--out", default=None, help="metrics.json yolu (verilirse run-dir = ust klasoru)")
    p.add_argument("--seed", type=int, default=int(os.environ.get("SEED", 0)))
    p.add_argument("--asama", type=int, choices=[1, 2, 3], default=3, help="1 duman · 2 on-ucus · 3 tam")
    p.add_argument("--epoch", type=int, default=None, help=f"varsayilan: asama on-ayari (tam={TAM_EPOCH})")
    p.add_argument("--max-ornek", type=int, default=None, help="egitim alt kumesi (duman); tam koşumda verilmez")
    p.add_argument("--max-val", type=int, default=None, help="val alt kumesi (yalniz duman)")
    p.add_argument("--model", default="efficientnet_b0.ra_in1k")
    p.add_argument("--img", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--optim", default="adam", help="timm create_optimizer_v2 adi (adam/adamw/sgd...)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--zamanlayici", choices=["sabit", "cosine"], default="sabit")
    p.add_argument("--isinma-epoch", type=int, default=0)
    p.add_argument("--rrc-olcek", default="0.08,1.0", help="RandomResizedCrop alan olcegi (timm varsayilani)")
    p.add_argument("--hflip", type=float, default=0.5)
    p.add_argument("--vflip", type=float, default=0.5)
    p.add_argument("--renk-titresim", type=float, default=0.2, help="parlaklik/kontrast/doygunluk (Karabiyik 0.2)")
    p.add_argument("--drop-rate", type=float, default=0.0)
    p.add_argument("--drop-path-rate", type=float, default=0.0)
    # varyant kancalari — varsayilan = baseline
    p.add_argument("--loss", default="ce", choices=sorted(KAYIPLAR))
    p.add_argument("--sampler", default="yok", choices=sorted(ORNEKLEYICILER))
    p.add_argument("--aug", default="standart", choices=sorted(ARTIRMALAR))
    p.add_argument("--metadata", default="yok", choices=["yok"])
    # cihaz — sessiz CPU dususu YOK
    p.add_argument("--cihaz", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                   help="float16 autocast (yalniz cuda; cpu'da kapali)")
    p.add_argument("--workers", type=int, default=-1, help="-1: min(8, cpu sayisi)")
    p.add_argument("--ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--hash-dogrula", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--timm-surum-kontrol", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--progress-her", type=int, default=50, help="kac iterasyonda bir progress.json")
    a = p.parse_args(argv)
    if a.out and not a.run_dir:
        a.run_dir = str(Path(a.out).resolve().parent)
    if not a.run_dir:
        p.error("--run-dir (veya --out ya da RUN_DIR ortam degiskeni) zorunlu")
    on = ASAMA_ONAYAR[a.asama]
    if a.epoch is None:
        a.epoch = on["epoch"]
    if a.max_ornek is None:
        a.max_ornek = on["max_ornek"]
    if a.max_val is None:
        a.max_val = on["max_val"]
    return a


def main(argv=None):
    a = arguman_ayristir(argv)
    t_bas = time.time()
    rd = Path(a.run_dir).resolve()
    rd.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    import timm
    from timm.data import resolve_data_config

    if a.timm_surum_kontrol and timm.__version__ != BEKLENEN_TIMM:
        raise SystemExit(f"HATA: timm {timm.__version__} != pinli {BEKLENEN_TIMM} (R1). "
                         f"pip install timm=={BEKLENEN_TIMM}")

    # ── cihaz: sessiz dusus yok ──
    if a.cihaz == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("HATA: --cihaz cuda ama torch.cuda.is_available()=False (sessiz CPU dususu yok).")
        cihaz = torch.device("cuda:0")
        cihaz_ad = f"cuda:0 / {torch.cuda.get_device_name(0)}"
        torch.backends.cudnn.benchmark = True  # hiz; tam determinizm yok (R5: seed bagli, bit-bit tekrar degil)
    else:
        cihaz = torch.device("cpu")
        cihaz_ad = f"cpu / {platform.processor() or platform.machine()} ({os.cpu_count()} cekirdek)"
    amp = bool(a.amp and cihaz.type == "cuda")
    print(f"[rakip] {simdi()} cihaz={cihaz_ad} amp={amp} torch={torch.__version__} timm={timm.__version__}")

    tohumla(a.seed)

    # ── veri ──
    splits = Path(a.splits)
    veri_kok = Path(a.veri_kok)
    if not veri_kok.exists():
        raise SystemExit(f"HATA: veri koku yok: {veri_kok}")
    js = splits / "isic2018_seed42.json"
    beklenen = None
    if a.hash_dogrula:
        if not js.exists():
            raise SystemExit(f"HATA: split json yok: {js}")
        beklenen = json.loads(js.read_text(encoding="utf-8")).get("dosyalar", {})
    tr = split_oku(splits, "train", beklenen)
    va = split_oku(splits, "val", beklenen)
    rv = split_oku(splits, "resmi_val", beklenen)
    tr_tam_n, va_tam_n = len(tr), len(va)
    tr = tabakali_alt_kume(tr, a.max_ornek)
    va = tabakali_alt_kume(va, a.max_val)
    tam_protokol = int(a.asama == 3 and a.epoch == TAM_EPOCH and len(tr) == tr_tam_n and len(va) == va_tam_n)
    sinif_sayilari = [sum(1 for r in tr if int(r["label_idx"]) == k) for k in range(len(SINIFLAR))]
    print(f"[rakip] train {len(tr)}/{tr_tam_n}  val {len(va)}/{va_tam_n}  resmi_val {len(rv)}  "
          f"sinif(train)={dict(zip(SINIFLAR, sinif_sayilari))}")

    # ── model (timm, rakip kodu) ──
    model = timm.create_model(a.model, pretrained=True, num_classes=len(SINIFLAR),
                              drop_rate=a.drop_rate, drop_path_rate=a.drop_path_rate)
    data_cfg = resolve_data_config({}, model=model)
    param_sayisi = sum(p.numel() for p in model.parameters())
    model.to(cihaz)
    if cihaz.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    tf_egitim = ARTIRMALAR[a.aug](a, data_cfg)
    tf_deger = degerlendirme_donusumu(a, data_cfg)
    print(f"[rakip] egitim donusumu: {tf_egitim}")
    print(f"[rakip] degerlendirme donusumu: {tf_deger}")

    nw = a.workers if a.workers >= 0 else min(8, os.cpu_count() or 1)
    g = torch.Generator()
    g.manual_seed(a.seed)
    ob_meta = None
    if a.onbellek:
        ob_meta = onbellek_meta(Path(a.onbellek), beklenen)
        print(f"[rakip] onbellek: {a.onbellek} kisa_kenar={ob_meta['kisa_kenar']} boyut={ob_meta['boyut_wh']}")
        Veri = lambda s, t: LezyonVeriOnbellek(s, Path(a.onbellek), t)  # noqa: E731
    else:
        Veri = lambda s, t: LezyonVeri(s, veri_kok, t)  # noqa: E731
    ds_tr = Veri(tr, tf_egitim)
    ornekleyici = ORNEKLEYICILER[a.sampler](a, tr, g)
    ortak = dict(num_workers=nw, pin_memory=(cihaz.type == "cuda"), worker_init_fn=worker_tohum,
                 persistent_workers=nw > 0)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=a.batch, shuffle=ornekleyici is None,
                                        sampler=ornekleyici, drop_last=False, generator=g, **ortak)
    dl_va = torch.utils.data.DataLoader(Veri(va, tf_deger), batch_size=a.eval_batch, shuffle=False, **ortak)
    dl_rv = torch.utils.data.DataLoader(Veri(rv, tf_deger), batch_size=a.eval_batch, shuffle=False, **ortak)
    onbellek_kisa = int(ob_meta["kisa_kenar"]) if ob_meta else 0

    # ── optimizer / zamanlayici / kayip ──
    from timm.optim import create_optimizer_v2
    opt = create_optimizer_v2(model, opt=a.optim, lr=a.lr, weight_decay=a.wd)
    zam = None
    if a.zamanlayici == "cosine":
        from timm.scheduler import CosineLRScheduler
        zam = CosineLRScheduler(opt, t_initial=a.epoch, warmup_t=a.isinma_epoch, warmup_lr_init=a.lr * 0.01,
                                lr_min=a.lr * 0.01)
    kayip_fn = KAYIPLAR[a.loss](a, sinif_sayilari).to(cihaz)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ── kayit ──
    cfg = {k: v for k, v in vars(a).items()}
    cfg.update({"baslangic": simdi(), "cihaz": cihaz_ad, "amp_etkin": amp, "workers": nw,
                "torch": torch.__version__, "timm": timm.__version__, "timm_commit_beklenen": BEKLENEN_TIMM_COMMIT,
                "numpy": np.__version__, "python": platform.python_version(), "platform": platform.platform(),
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if cihaz.type == "cuda" else None,
                "data_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in data_cfg.items()},
                "n_train": len(tr), "n_val": len(va), "n_resmi_val": len(rv), "tam_protokol": tam_protokol,
                "split_hash": beklenen and {k: v for k, v in beklenen.items() if "test" not in k},
                "param_sayisi": param_sayisi, "egitim_donusumu": str(tf_egitim), "onbellek_meta": ob_meta,
                "degerlendirme_donusumu": str(tf_deger)})
    atomik_json(rd / "rakip_config.json", cfg)

    gecmis_yol = rd / "gecmis.csv"
    with open(gecmis_yol, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_bacc", "val_auc_makro", "val_acc", "val_nll",
                                "val_bacc_resmi_val", "epoch_sure_sn"])

    durum = {"adim": 0, "epoch": 0, "iter": 0, "toplam_epoch": a.epoch}

    def progress(**ek):
        durum.update(ek)
        atomik_json(rd / "progress.json", durum)

    progress(asama=a.asama)

    en_iyi = {"bacc": -1.0, "epoch": -1}
    en_iyi_durum = None
    en_iyi_va = en_iyi_rv = None
    son_va = None
    epoch_sureleri = []
    goruntu_sayisi = 0
    t_egitim = time.time()
    it = 0
    for ep in range(1, a.epoch + 1):
        t_ep = time.time()
        model.train()
        toplam, n = 0.0, 0
        lr_simdi = opt.param_groups[0]["lr"]
        for x, y in dl_tr:
            x = x.to(cihaz, non_blocking=True)
            y = y.to(cihaz, non_blocking=True)
            if cihaz.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=cihaz.type, dtype=torch.float16, enabled=amp):
                logit = model(x)
                kayip = kayip_fn(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(kayip).backward()
            scaler.step(opt)
            scaler.update()
            kv = float(kayip.detach())
            toplam += kv * x.size(0)
            n += x.size(0)
            it += 1
            if it % a.progress_her == 0:
                progress(iter=it, loss=toplam / max(n, 1), train_loss=toplam / max(n, 1))
            if not math.isfinite(kv):
                progress(iter=it, loss=float("nan"), train_loss=float("nan"))
                raise SystemExit(f"HATA: epoch {ep} iter {it}: kayip sonlu degil ({kv}) — iraksama")
        goruntu_sayisi += n
        train_loss = toplam / max(n, 1)
        if zam is not None:
            zam.step(ep)

        y_va, p_va = tahmin_et(model, dl_va, cihaz, amp)
        m_va = metrikler(y_va, p_va)
        y_rv, p_rv = tahmin_et(model, dl_rv, cihaz, amp)
        m_rv = metrikler(y_rv, p_rv)
        ep_sure = time.time() - t_ep
        epoch_sureleri.append(ep_sure)
        son_va = m_va
        if m_va["bacc"] > en_iyi["bacc"]:  # esitlikte erken epoch kalir
            en_iyi = {"bacc": m_va["bacc"], "epoch": ep}
            en_iyi_va = (y_va, p_va, m_va)
            en_iyi_rv = (y_rv, p_rv, m_rv)
            if a.ckpt:
                en_iyi_durum = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        with open(gecmis_yol, "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([ep, f"{lr_simdi:.3e}", f"{train_loss:.5f}", f"{m_va['bacc']:.5f}",
                                    f"{m_va['auc_makro']:.5f}", f"{m_va['acc']:.5f}", f"{m_va['nll']:.5f}",
                                    f"{m_rv['bacc']:.5f}", f"{ep_sure:.1f}"])
        progress(adim=ep, epoch=ep, iter=it, loss=train_loss, train_loss=train_loss, val_bacc=m_va["bacc"],
                 val_auc_makro=m_va["auc_makro"], en_iyi_val_bacc=en_iyi["bacc"], en_iyi_epoch=en_iyi["epoch"])
        print(f"[rakip] epoch {ep}/{a.epoch} lr={lr_simdi:.2e} train_loss={train_loss:.4f} "
              f"val_bacc={m_va['bacc']:.4f} val_auc={m_va['auc_makro']:.4f} val_acc={m_va['acc']:.4f} "
              f"resmi_val_bacc={m_rv['bacc']:.4f} ({ep_sure:.1f}s)")

    egitim_sure = time.time() - t_egitim
    y_va, p_va, m_va = en_iyi_va
    y_rv, p_rv, m_rv = en_iyi_rv
    tahmin_csv(rd / "val_pred.csv", va, y_va, p_va, m_va["tahmin"])
    tahmin_csv(rd / "resmi_val_pred.csv", rv, y_rv, p_rv, m_rv["tahmin"])
    if a.ckpt and en_iyi_durum is not None:
        (rd / "ckpt").mkdir(exist_ok=True)
        torch.save({"model": a.model, "num_classes": len(SINIFLAR), "siniflar": SINIFLAR,
                    "epoch": en_iyi["epoch"], "state_dict": en_iyi_durum}, rd / "ckpt" / "best.pt")

    M = {
        "val_bacc": m_va["bacc"],
        "val_auc_makro": m_va["auc_makro"],
        "val_acc": m_va["acc"],
        "val_f1_makro": m_va["f1_makro"],
        "val_nll": m_va["nll"],
        "val_ece": m_va["ece"],
        "val_bacc_son_epoch": son_va["bacc"],  # Karabiyik 2026 protokolu (son epoch) ile kiyas icin
        "val_bacc_resmi_val": m_rv["bacc"],
        "val_auc_makro_resmi_val": m_rv["auc_makro"],
        "val_acc_resmi_val": m_rv["acc"],
    }
    for c in SINIFLAR:
        M[f"val_recall_{c}"] = m_va["recall"][c]
    M.update({
        "en_iyi_epoch": en_iyi["epoch"],
        "epoch_sayisi": a.epoch,
        "tam_protokol": tam_protokol,
        "asama": a.asama,
        "n_train": len(tr),
        "n_val": len(va),
        "egitim_sure_sn": round(egitim_sure, 1),
        "toplam_sure_sn": round(time.time() - t_bas, 1),
        "epoch_sure_ort_sn": round(float(np.mean(epoch_sureleri)), 2),
        "egitim_goruntu_per_sn": round(goruntu_sayisi / max(sum(epoch_sureleri), 1e-9), 1),
        "param_sayisi": param_sayisi,
        "onbellek_kisa_kenar": onbellek_kisa,
        "workers": nw,
        "gpu_bellek_max_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cihaz.type == "cuda" else 0.0,
        "cihaz": cihaz_ad,
        "alt_grup": {**{f"recall_{c}": m_va["recall"][c] for c in SINIFLAR},
                     **{f"auc_{c}": m_va["auc"][c] for c in SINIFLAR}},
    })
    # JSON'da NaN yazilmasin (kosum/leaderboard sonluluk denetimi) → None yerine anahtari atla
    M = {k: v for k, v in M.items() if not (isinstance(v, float) and not math.isfinite(v))}
    M["alt_grup"] = {k: v for k, v in M["alt_grup"].items() if math.isfinite(v)}
    for k in M:
        assert not k.startswith("test"), "metrics.json'a kilitli bolum metrigi yazilamaz (M4)"
    atomik_json(rd / "metrics.json", M)
    progress(bitti=True)
    print(f"[rakip] BITTI en_iyi_epoch={en_iyi['epoch']} val_bacc={M['val_bacc']:.4f} "
          f"val_auc_makro={M.get('val_auc_makro', float('nan')):.4f} sure={egitim_sure:.1f}s → {rd / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
