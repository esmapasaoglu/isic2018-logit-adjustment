#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ortam_raporu.py — Deneyin koşacağı makinenin gerçek durumunu ölçer ve yazar.
Faz K1 (Ortam ve Bütçe) kapısının girdisidir. Tahmin yok: nvidia-smi / torch gerçekten çağrılır.

Kullanım:
  python ortam_raporu.py --cikti env/ortam.md            # yerel makine
  python ortam_raporu.py --cikti env/ortam.md --json env/ortam.json
Uzak makine için aynı betik ssh ile karşı tarafta koşturulur:
  ssh kullanici@sunucu "python3 - --json -" < ortam_raporu.py

Çıkış kodu: 0 = GPU var ve kullanılabilir; 10 = GPU yok (CPU-only); 20 = torch yok.
Bu kodu şef okur; "GPU var mı?" sorusu ÇIKARSANMAZ, buradan okunur.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def sh(cmd, timeout=20):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()
    except Exception as e:  # noqa
        return 127, "", str(e)


def gpu_bilgisi():
    out = {"nvidia_smi": None, "gpular": [], "surucu": None, "cuda_surucu": None}
    if shutil.which("nvidia-smi"):
        rc, o, _ = sh("nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version "
                      "--format=csv,noheader,nounits")
        if rc == 0 and o:
            out["nvidia_smi"] = True
            for line in o.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    out["gpular"].append({"ad": parts[0], "bellek_mb": int(float(parts[1])),
                                          "kullanilan_mb": int(float(parts[2])),
                                          "kullanim_yuzde": int(float(parts[3]))})
                    out["surucu"] = parts[4]
        else:
            out["nvidia_smi"] = False
    else:
        out["nvidia_smi"] = False
    return out


def torch_bilgisi():
    out = {"kurulu": False}
    try:
        import torch  # type: ignore
        out.update({"kurulu": True, "surum": torch.__version__,
                    "cuda_derlenmis": torch.version.cuda,
                    "cuda_kullanilabilir": bool(torch.cuda.is_available())})
        if out["cuda_kullanilabilir"]:
            out["cihazlar"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        # MPS (Apple) bilgisi
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        out["mps"] = bool(mps and mps.is_available())
    except Exception as e:  # noqa
        out["hata"] = str(e)[:200]
    return out


def bellek_disk():
    out = {}
    try:
        import psutil  # type: ignore
        vm = psutil.virtual_memory()
        out["ram_gb"] = round(vm.total / 2**30, 1)
        out["ram_bos_gb"] = round(vm.available / 2**30, 1)
    except Exception:
        if platform.system() == "Linux":
            rc, o, _ = sh("free -g | awk '/Mem:/{print $2, $7}'")
            if rc == 0 and o:
                t, a = o.split()[:2]
                out["ram_gb"], out["ram_bos_gb"] = float(t), float(a)
        elif platform.system() == "Windows":
            rc, o, _ = sh('powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize"')
            if rc == 0 and o.strip().isdigit():
                out["ram_gb"] = round(int(o) / 2**20, 1)
    try:
        du = shutil.disk_usage(os.getcwd())
        out["disk_bos_gb"] = round(du.free / 2**30, 1)
    except Exception:
        pass
    return out


def paketler():
    adaylar = ["torch", "torchvision", "torchaudio", "transformers", "datasets", "peft", "timm",
               "ultralytics", "medmnist", "xgboost", "lightgbm", "catboost", "recbole", "torch_geometric",
               "sklearn", "numpy", "pandas", "scipy", "setfit", "sentence_transformers"]
    out = {}
    for m in adaylar:
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:
            pass
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cikti", help="Markdown rapor yolu (yoksa stdout)")
    p.add_argument("--json", help="JSON rapor yolu ('-' = stdout)")
    a = p.parse_args()

    r = {
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "makine": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "python_yolu": sys.executable,
        "gpu": gpu_bilgisi(),
        "torch": torch_bilgisi(),
        "kaynak": bellek_disk(),
        "paketler": paketler(),
        "araclar": {t: bool(shutil.which(t)) for t in ("git", "uv", "conda", "pip", "ssh", "nvcc", "docker")},
    }
    gpu_var = bool(r["gpu"]["gpular"]) or bool(r["torch"].get("cuda_kullanilabilir"))
    if not r["torch"]["kurulu"]:
        rc, karar = 20, "torch KURULU DEĞİL — ortam kurulmadan koşum başlatılamaz"
    elif gpu_var:
        rc, karar = 0, "GPU kullanılabilir — GPU-sınıfı işler burada koşabilir"
    else:
        rc, karar = 10, "GPU YOK — bu makinede yalnız CPU-uygun konular (konu_sec.py list --gpu-yok); GPU isteyen konu için hesaplama-hedefi.md menüsü (C uzak / D Colab / E konu değiştir)"
    r["karar"] = {"cikis_kodu": rc, "ozet": karar}

    py_uyari = ""
    maj, min_ = sys.version_info[:2]
    if (maj, min_) >= (3, 13):
        py_uyari = (f"\n> ⚠️ Python {maj}.{min_}: PyTorch/CUDA tekerlekleri için genelde çok yeni. "
                    "Deney ortamı için ayrı bir Python 3.10–3.12 sanal ortam kur (`uv venv -p 3.11`).")
    if "arm" in platform.machine().lower() or "aarch64" in platform.machine().lower():
        py_uyari += "\n> ⚠️ ARM mimarisi: CUDA yok; NVIDIA GPU işleri için x86_64 Linux hedef gerekir."

    md = [f"# Ortam Raporu — {r['makine']}", f"*{r['zaman']}*", "",
          f"**KARAR:** `{rc}` — {karar}{py_uyari}", "",
          "| Alan | Değer |", "|---|---|",
          f"| OS | {r['os']} |", f"| Python | {r['python']} (`{r['python_yolu']}`) |",
          f"| GPU (nvidia-smi) | {', '.join(g['ad']+' '+str(g['bellek_mb'])+' MB' for g in r['gpu']['gpular']) or 'yok / nvidia-smi bulunamadı'} |",
          f"| Sürücü | {r['gpu']['surucu'] or '—'} |",
          f"| torch | {r['torch'].get('surum','KURULU DEĞİL')} · CUDA derlenmiş: {r['torch'].get('cuda_derlenmis','—')} · kullanılabilir: {r['torch'].get('cuda_kullanilabilir','—')} |",
          f"| RAM | {r['kaynak'].get('ram_gb','?')} GB (boş {r['kaynak'].get('ram_bos_gb','?')}) |",
          f"| Disk boş | {r['kaynak'].get('disk_bos_gb','?')} GB |",
          f"| Araçlar | {', '.join(k for k,v in r['araclar'].items() if v) or '—'} |",
          "", "## Kurulu paketler",
          "\n".join(f"- {k} {v}" for k, v in sorted(r["paketler"].items())) or "- (ilgili paket yok)"]
    text = "\n".join(md) + "\n"

    if a.cikti:
        os.makedirs(os.path.dirname(a.cikti) or ".", exist_ok=True)
        with open(a.cikti, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"yazıldı: {a.cikti}")
    else:
        print(text)
    if a.json:
        js = json.dumps(r, ensure_ascii=False, indent=2)
        if a.json == "-":
            print(js)
        else:
            os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
            with open(a.json, "w", encoding="utf-8") as f:
                f.write(js)
    return rc


if __name__ == "__main__":
    sys.exit(main())
