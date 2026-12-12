#!/bin/bash
# K4 tur 2 kosumu (ebeveyn H01 la_tau1): H04 RandAugment, H05 384 px, H06 Shades of Gray (duman + on-ucus);
# tam asama H04 + H05 (s0-s2). H06 TAM asamasi bu betikte YOK (kosullu kart -> ayri kuyruk tur2b, colab/tur2b_baslat.sh).
# Tek tmux icinde: veri -> WS (3 paket) -> timm -> onbellek_256 + onbellek_384 -> birim kontrol -> kuyruk -> tur2 kademeli
#   -> log denetimi -> beklenti asama 3 -> paket -> Drive. Yeni VM varsayimi (runs/ bos; tur1 H01 kosumlari YOK).
# Yukle: /content/{veri_indir.py, isic34_ws_paket.zip, isic34_ws_paket_tur1.zip, isic34_ws_paket_tur2.zip, tur2_baslat.sh}
# Baslat: tmux new -d -s tur2 'bash /content/tur2_baslat.sh > /content/tur2.log 2>&1'
# Drive: drive.mount('/content/drive') notebook'ta onceden yapilmis olmali (yoksa senkron sessizce atlanir).
set -x
LOG=/content/tur2.log
SYNC=/content/drive/MyDrive/isic34_sync_tur2
VERI=/content/isic34/data/isic2018
OB256=/content/isic34/data/onbellek_256
OB384=/content/isic34/data/onbellek_384
OUT=/content/isic34/paket_out_tur2
senkron() { [ -d /content/drive/MyDrive ] || return 0; mkdir -p $SYNC; cd /content/isic34/WS 2>/dev/null || return 0
  cp -ru runs sonuclar kuyruk env $SYNC/ 2>/dev/null; cp -u $LOG $SYNC/ 2>/dev/null; date -u +%FT%TZ > $SYNC/SON_SENKRON; }
( while true; do senkron; sleep 180; done ) &
SENKRON_PID=$!
dur() { echo "DURDU: $1 $(date -u +%FT%TZ)"; ( senkron ); kill $SENKRON_PID 2>/dev/null; echo "HEPSI_BITTI (HATA: $1) $(date -u +%FT%TZ)"; exit 1; }
export PYTHONIOENCODING=utf-8 HF_HOME=/content/isic34/hf_cache
mkdir -p /content/isic34/data /content/isic34/hf_cache
cd /content
echo "TUR2_BASLADI $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# 1) veri (SHA256 dogrulamali; idempotent)
python /content/veri_indir.py --hedef /content/isic34/data; VERI_RC=$?; echo VERI_RC=$VERI_RC
[ $VERI_RC -eq 0 ] || dur "veri_indir rc=$VERI_RC"

# 2) WS: taban paket + tur1 + tur2 (sirayla; sonraki oncekini gunceller)
unzip -q -o isic34_ws_paket.zip -d /content && unzip -q -o isic34_ws_paket_tur1.zip -d /content \
  && unzip -q -o isic34_ws_paket_tur2.zip -d /content || dur "unzip"

# 3) timm pin
pip install -q timm==1.0.31; PIP_RC=$?; echo PIP_RC=$PIP_RC
[ $PIP_RC -eq 0 ] || dur "pip rc=$PIP_RC"
cd /content/isic34/WS
pip freeze > env/requirements-colab-tur2.lock

# 4) onbellekler (onbellek_olustur.py degistirilmeden; 256: ebeveyn/H04/H06/ref kolu; 384: yalniz H05)
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB256 --kisa-kenar 256 --isci 2; R1=$?; echo ONBELLEK256_RC=$R1
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB384 --kisa-kenar 384 --isci 2; R2=$?; echo ONBELLEK384_RC=$R2
[ $R1 -eq 0 ] && [ $R2 -eq 0 ] || dur "onbellek rc=$R1/$R2"
mkdir -p sonuclar/onbellek-tur2
cp $OB256/onbellek.json sonuclar/onbellek-tur2/onbellek_256.json; cp $OB384/onbellek.json sonuclar/onbellek-tur2/onbellek_384.json
python - <<'EOF'
import json
a = json.load(open("/content/isic34/data/onbellek_256/onbellek.json")); b = json.load(open("/content/isic34/data/onbellek_384/onbellek.json"))
for k in ("kisa_kenar", "boyut_wh", "n", "interpolasyon", "tamam", "sure_sn", "boyut_bayt"):
    print(f"ONBELLEK {k:14s} 256={a.get(k)}  384={b.get(k)}")
print("ONBELLEK split_sha256 esit:", a["split_sha256"] == b["split_sha256"])
EOF
df -h /content | tail -1; free -g | head -2

# 5) birim kontrol (K4 ATLANDI beklenir: tur1 kosumlari bu VM'de yok). KALDI -> kuyruk BASLAMAZ.
python scripts/tur2_birim_kontrol.py --onbellek $OB256 --onbellek-384 $OB384 > sonuclar/tur2-birim-kontrol-colab.txt 2>&1; BIRIM_RC=$?
grep -E "^\[(KALDI|ATLANDI)\]|tur2-birim\]" sonuclar/tur2-birim-kontrol-colab.txt; echo BIRIM_RC=$BIRIM_RC
[ $BIRIM_RC -eq 0 ] || dur "birim kontrol rc=$BIRIM_RC"

# 6) kuyruk dosyasi (paketteki ile ayni yollar -> 'zaten ayni', dokunulmaz)
python scripts/tur2_kuyruk_olustur.py --kok . --sk ../SK --veri-kok $VERI --onbellek $OB256 --onbellek-384 $OB384 | tail -2
[ ${PIPESTATUS[0]} -eq 0 ] || dur "tur2_kuyruk_olustur"
python ../SK/kuyruk.py --kok . liste

# 7) kademeli kuyruk: asama 1 (duman) -> kapi -> asama 2 (on-ucus + ref kolu) -> kapi -> asama 3 (H04, H05 tam)
echo "KUYRUK_BASLADI $(date -u +%FT%TZ)"
python ../SK/kuyruk.py --kok . kos tur2 --kademeli; KUYRUK_RC=$?; echo KUYRUK_RC=$KUYRUK_RC
cat runs/kuyruklar/tur2.KUYRUK.done 2>/dev/null | head -20

# 8) log denetimi (kart 'Ek denetim (log)' maddeleri) + beklenti asama 3 (kapi degil; rc=1 'veri yok' UYARISI beklenir)
python scripts/tur2_birim_kontrol.py --kuyruk-log tur2 > sonuclar/tur2-log-denetim.txt 2>&1; echo LOGDENETIM_RC=$?
grep -E "^\[KALDI\]|tur2-birim\]" sonuclar/tur2-log-denetim.txt
python ../SK/beklenti_kontrol.py --kok . --kuyruk tur2 --asama 3 > /content/isic34/beklenti3_tur2.txt 2>&1; echo BEKLENTI3_RC=$?
head -5 /content/isic34/beklenti3_tur2.txt

# 9) paket (runs ckpt haric; kuyruk, sonuclar, env) + Drive
python scripts/runs_paketle.py --kok . --cikti $OUT --sadece-kuyruk tur2
cp sonuclar/beklenti-tur2-asama*.md $OUT/ 2>/dev/null
ls -la $OUT
( senkron ); [ -d /content/drive/MyDrive ] && cp -u $OUT/* $SYNC/ 2>/dev/null; kill $SENKRON_PID 2>/dev/null
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
