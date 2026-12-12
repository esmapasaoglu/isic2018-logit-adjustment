#!/bin/bash
# Tur1 yeniden koşumu (VM kaybı 2026-12-01 19:35 UTC sonrası). Tek tmux içinde: veri -> WS -> önbellek -> tur1 kuyruk -> paket.
# Yükle: /content/{veri_indir.py, isic34_ws_paket.zip, isic34_ws_paket_tur1.zip, tur1_yeniden.sh}
set -x
# Drive ara kaydı (2. VM kaybından sonra): drive.mount kullanıcı onayıyla notebook'ta yapılmış olmalı.
SYNC=/content/drive/MyDrive/isic34_sync
senkron() { [ -d /content/drive/MyDrive ] || return 0; mkdir -p $SYNC; cd /content/isic34/WS 2>/dev/null || return 0
  cp -ru runs sonuclar kuyruk env $SYNC/ 2>/dev/null; cp -u /content/tur1r.log $SYNC/ 2>/dev/null; date -u +%FT%TZ > $SYNC/SON_SENKRON; }
( while true; do senkron; sleep 180; done ) &
SENKRON_PID=$!
export PYTHONIOENCODING=utf-8 HF_HOME=/content/isic34/hf_cache
mkdir -p /content/isic34/data /content/isic34/hf_cache
cd /content
python /content/veri_indir.py --hedef /content/isic34/data; echo VERI_RC=$?
unzip -q -o isic34_ws_paket.zip -d /content && unzip -q -o isic34_ws_paket_tur1.zip -d /content
pip install -q timm==1.0.31; echo PIP_RC=$?
cd /content/isic34/WS
pip freeze > env/requirements-colab-tur1r.lock
python scripts/onbellek_olustur.py --veri-kok /content/isic34/data/isic2018 --splits data/splits --cikti /content/isic34/data/onbellek_256 --kisa-kenar 256 --isci 2; echo ONBELLEK_RC=$?
python scripts/tur1_birim_kontrol.py --no-agirlik-yaz 2>&1 | tail -3
python scripts/tur1_kuyruk_olustur.py --kok . --sk ../SK --veri-kok /content/isic34/data/isic2018 --onbellek /content/isic34/data/onbellek_256 | tail -2
python ../SK/kuyruk.py --kok . liste
echo "KUYRUK_BASLADI $(date -u +%FT%TZ)"
python ../SK/kuyruk.py --kok . kos tur1 --kademeli; echo KUYRUK_RC=$?
python ../SK/beklenti_kontrol.py --kok . --kuyruk tur1 --asama 3 > /content/isic34/beklenti3.txt 2>&1; echo BEKLENTI3_RC=$?
python scripts/runs_paketle.py --kok . --cikti /content/isic34/paket_out --sadece-kuyruk tur1
cp sonuclar/beklenti-tur1-asama*.md /content/isic34/paket_out/ 2>/dev/null
ls -la /content/isic34/paket_out
senkron; cp -u /content/isic34/paket_out/* $SYNC/ 2>/dev/null; kill $SENKRON_PID
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
