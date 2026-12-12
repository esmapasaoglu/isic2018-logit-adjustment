#!/bin/bash
# K4 tur 2b: KOSULLU kart H06 (h06-renk-sog) TAM asamasi (s0-s2, 20 ep). YALNIZ SEF KARARIYLA:
#   (i) tur2 asama-2 kapisi gecti ve tur2_ikincil.py'de h06 on-ucus epoch sure orani <= 2.0;
#   (ii) SIRALAMA tur 2 butce kapisi: tur-2 kumulatif <= 8.5 GPU-saat (UZAT kuyrugu oncelikli; adi tur2c);
#   (iii) ebeveyn hala h01-la-kayip.
# tur2_baslat.sh ile ayni VM'de kosulursa veri/WS/onbellek_256 hazirdir (adimlar idempotent, atlanir).
# Yukle (yeni VM ise): /content/{veri_indir.py, isic34_ws_paket.zip, isic34_ws_paket_tur1.zip, isic34_ws_paket_tur2.zip, tur2b_baslat.sh}
# Baslat: tmux new -d -s tur2b 'bash /content/tur2b_baslat.sh > /content/tur2b.log 2>&1'
set -x
LOG=/content/tur2b.log
SYNC=/content/drive/MyDrive/isic34_sync_tur2b
VERI=/content/isic34/data/isic2018
OB256=/content/isic34/data/onbellek_256
OB384=/content/isic34/data/onbellek_384
OUT=/content/isic34/paket_out_tur2b
senkron() { [ -d /content/drive/MyDrive ] || return 0; mkdir -p $SYNC; cd /content/isic34/WS 2>/dev/null || return 0
  cp -ru runs sonuclar kuyruk env $SYNC/ 2>/dev/null; cp -u $LOG $SYNC/ 2>/dev/null; date -u +%FT%TZ > $SYNC/SON_SENKRON; }
( while true; do senkron; sleep 180; done ) &
SENKRON_PID=$!
dur() { echo "DURDU: $1 $(date -u +%FT%TZ)"; ( senkron ); kill $SENKRON_PID 2>/dev/null; echo "HEPSI_BITTI (HATA: $1) $(date -u +%FT%TZ)"; exit 1; }
export PYTHONIOENCODING=utf-8 HF_HOME=/content/isic34/hf_cache
mkdir -p /content/isic34/data /content/isic34/hf_cache
cd /content
echo "TUR2B_BASLADI $(date -u +%FT%TZ)"
if [ ! -d /content/isic34/WS ]; then
  python /content/veri_indir.py --hedef /content/isic34/data || dur "veri_indir"
  unzip -q -o isic34_ws_paket.zip -d /content && unzip -q -o isic34_ws_paket_tur1.zip -d /content \
    && unzip -q -o isic34_ws_paket_tur2.zip -d /content || dur "unzip"
fi
python -c "import timm; assert timm.__version__ == '1.0.31'" || pip install -q timm==1.0.31 || dur "pip"
cd /content/isic34/WS
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB256 --kisa-kenar 256 --isci 2 || dur "onbellek_256"
# kuyruk dosyasi (paketteki ile ayni; tur2b.beklenti.json ondan ONCE yazildi)
python scripts/tur2_kuyruk_olustur.py --kok . --sk ../SK --ad tur2b --veri-kok $VERI --onbellek $OB256 --onbellek-384 $OB384 | tail -2
[ ${PIPESTATUS[0]} -eq 0 ] || dur "tur2_kuyruk_olustur tur2b"
python ../SK/kuyruk.py --kok . liste
echo "KUYRUK_BASLADI $(date -u +%FT%TZ)"
python ../SK/kuyruk.py --kok . kos tur2b --kademeli; echo KUYRUK_RC=$?
python scripts/tur2_birim_kontrol.py --kuyruk-log tur2b > sonuclar/tur2b-log-denetim.txt 2>&1; echo LOGDENETIM_RC=$?
python ../SK/beklenti_kontrol.py --kok . --kuyruk tur2b --asama 3 > /content/isic34/beklenti3_tur2b.txt 2>&1; echo BEKLENTI3_RC=$?
python scripts/runs_paketle.py --kok . --cikti $OUT --sadece-kuyruk tur2b
cp sonuclar/beklenti-tur2b-asama*.md $OUT/ 2>/dev/null
ls -la $OUT
( senkron ); [ -d /content/drive/MyDrive ] && cp -u $OUT/* $SYNC/ 2>/dev/null; kill $SENKRON_PID 2>/dev/null
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
