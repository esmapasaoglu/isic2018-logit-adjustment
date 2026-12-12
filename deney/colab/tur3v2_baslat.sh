#!/bin/bash
# K4 tur 3b: GUC UZATMASI (SIRALAMA Tur 3; karar degistirmez, M9) — kuyruk tur3b, yalniz TAM asama:
#   h05-cozunurluk-384 s3,s4 (onbellek_384, 384 px) -> h01-la-kayip s3,s4 (onbellek_256, 224 px).
#   Komutlar tur2/tur1 tam komutlarinin aynisi (yalniz --seed); varyant adlari korunur -> leaderboard n=5.
# tur3'ten BAGIMSIZ, ayri baslatilir; tur3 bitince otomatik baslatma YOK. Sira (SIRALAMA): kart tam kosumlarindan sonra,
#   varyant UZAT'larindan (tur3c) once.
# Idempotent: ayni VM'de veri / WS / onbellek_256 / onbellek_384 hazirsa atlanir, WS'ye yalniz tur3 paketi uzerine acilir;
#   yeni VM'de bastan kurar (veri_indir -> 4 WS paketi sirayla -> timm==1.0.31 -> iki onbellek).
# Yukle (yeni VM): /content/{veri_indir.py, isic34_ws_paket.zip, isic34_ws_paket_tur1.zip, isic34_ws_paket_tur2.zip,
#                            isic34_ws_paket_tur3.zip, tur3b_baslat.sh}
#       (ayni VM): /content/{isic34_ws_paket_tur3.zip (tur3 icin acildiysa gerekmez ama zararsiz), tur3b_baslat.sh}
# Baslat: tmux new -d -s tur3b 'bash /content/tur3b_baslat.sh > /content/tur3b.log 2>&1'
# Drive: drive.mount('/content/drive') notebook'ta onceden yapilmis olmali (yoksa senkron sessizce atlanir).
# tur3 ve tur3b ayni GPU'da ESZAMANLI kosmaz: diger kuyruk canliysa bu betik durur.
set -x
AD=tur3-v2
LOG=/content/$AD.log
SYNC=/content/drive/MyDrive/isic34_sync_$AD
VERI=/content/isic34/data/isic2018
OB256=/content/isic34/data/onbellek_256
OB384=/content/isic34/data/onbellek_384
OUT=/content/isic34/paket_out_$AD
WSD=/content/isic34/WS
senkron() { [ -d /content/drive/MyDrive ] || return 0; mkdir -p $SYNC; cd $WSD 2>/dev/null || return 0
  cp -ru runs sonuclar kuyruk env $SYNC/ 2>/dev/null; cp -u $LOG $SYNC/ 2>/dev/null; date -u +%FT%TZ > $SYNC/SON_SENKRON; }
( while true; do senkron; sleep 180; done ) &
SENKRON_PID=$!
dur() { echo "DURDU: $1 $(date -u +%FT%TZ)"; ( senkron ); kill $SENKRON_PID 2>/dev/null; echo "HEPSI_BITTI (HATA: $1) $(date -u +%FT%TZ)"; exit 1; }
export PYTHONIOENCODING=utf-8 HF_HOME=/content/isic34/hf_cache
mkdir -p /content/isic34/data /content/isic34/hf_cache
cd /content
echo "TUR3V2_BASLADI $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv

# 0) diger kuyruk (tur3) bu VM'de canli mi? (ayni GPU'da iki egitim ayni anda kosmaz)
DIGER=$WSD/runs/kuyruklar/tur3.baslat.json
if [ -f $DIGER ] && [ ! -f $WSD/runs/kuyruklar/tur3.KUYRUK.done ]; then
  PID=$(python -c "import json;print(json.load(open('$DIGER')).get('pid',0))")
  kill -0 $PID 2>/dev/null && dur "tur3 kuyrugu canli (pid $PID) — bitmesini bekle"
fi

# 1) veri (SHA256 dogrulamali). Rapor 11/11 hatasiz ve veri klasoru varsa atlanir; aksi halde veri_indir (idempotent).
VERI_HAZIR=$(python - <<'EOF'
import json, os
p = "/content/isic34/data/raw/indirme_raporu.json"
try:
    r = json.load(open(p, encoding="utf-8"))["dosyalar"]
    ok = len(r) >= 11 and all(not d.get("hata") and d.get("sha256_eslesme") is not False for d in r) \
         and os.path.isdir("/content/isic34/data/isic2018/ISIC2018_Task3_Training_Input")
except Exception:
    ok = False
print(1 if ok else 0)
EOF
)
if [ "$VERI_HAZIR" = "1" ]; then echo "VERI hazir — atlandi"; else
  python /content/veri_indir.py --hedef /content/isic34/data; VERI_RC=$?; echo VERI_RC=$VERI_RC
  [ $VERI_RC -eq 0 ] || dur "veri_indir rc=$VERI_RC"
fi

# 2) WS: yoksa taban + tur1 + tur2 + tur3 sirayla; varsa yalniz tur3 paketi uzerine (runs/ dokunulmaz)
if [ ! -d $WSD ]; then
  [ -f isic34_ws_paket_tur3.zip ] || dur "isic34_ws_paket_tur3.zip yok"
  unzip -q -o isic34_ws_paket.zip -d /content && unzip -q -o isic34_ws_paket_tur1.zip -d /content \
    && unzip -q -o isic34_ws_paket_tur2.zip -d /content && unzip -q -o isic34_ws_paket_tur3.zip -d /content || dur "unzip (yeni VM)"
elif [ -f isic34_ws_paket_tur3.zip ]; then
  echo "WS mevcut — tur3 paketi uzerine aciliyor"
  unzip -q -o isic34_ws_paket_tur3.zip -d /content || dur "unzip tur3"
else
  [ -f $WSD/scripts/tur3_kuyruk_olustur.py ] || dur "WS'de tur3 dosyalari yok ve isic34_ws_paket_tur3.zip yok"
  echo "WS mevcut ve tur3 dosyalari acik — paket adimi atlandi"
fi

# 3) timm pin (kuruluysa atla)
python -c "import timm; assert timm.__version__ == '1.0.31'" 2>/dev/null || pip install -q timm==1.0.31 || dur "pip"
cd $WSD
pip freeze > env/requirements-colab-$AD.lock

# 4) onbellekler (onbellek_olustur.py idempotent: ayni parametre + split hash ile tamamsa atlar). H05 s3,s4 onbellek_384,
#    H01 s3,s4 onbellek_256.
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB256 --kisa-kenar 256 --isci 2; R1=$?; echo ONBELLEK256_RC=$R1
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB384 --kisa-kenar 384 --isci 2; R2=$?; echo ONBELLEK384_RC=$R2
[ $R1 -eq 0 ] && [ $R2 -eq 0 ] || dur "onbellek rc=$R1/$R2"
mkdir -p sonuclar/onbellek-$AD
cp $OB256/onbellek.json sonuclar/onbellek-$AD/onbellek_256.json; cp $OB384/onbellek.json sonuclar/onbellek-$AD/onbellek_384.json
python - <<'EOF'
import json
a = json.load(open("/content/isic34/data/onbellek_256/onbellek.json")); b = json.load(open("/content/isic34/data/onbellek_384/onbellek.json"))
for k in ("kisa_kenar", "boyut_wh", "n", "interpolasyon", "tamam", "olusturma"):
    print(f"ONBELLEK {k:14s} 256={a.get(k)}  384={b.get(k)}")
print("ONBELLEK split_sha256 esit:", a["split_sha256"] == b["split_sha256"])
EOF
df -h /content | tail -1; free -g | head -2

# 5) birim kontrol (yeni VM'de K0b/K2i/K4d/K6 ATLANDI beklenir). KALDI -> kuyruk BASLAMAZ.
python scripts/tur3_birim_kontrol.py --onbellek $OB256 --onbellek-384 $OB384 > sonuclar/$AD-birim-kontrol-colab.txt 2>&1; BIRIM_RC=$?
grep -E "^\[(KALDI|ATLANDI)\]|tur3-birim\]" sonuclar/$AD-birim-kontrol-colab.txt; echo BIRIM_RC=$BIRIM_RC
[ $BIRIM_RC -eq 0 ] || dur "birim kontrol rc=$BIRIM_RC"

# 6) kuyruk dosyasi (paketteki ile ayni yollar -> 'zaten ayni', dokunulmaz; beklenti dosyasi ondan ONCE yazildi)
cp /content/tur3-v2.beklenti.json kuyruk/ && sleep 2 && cp /content/tur3-v2.jsonl kuyruk/; ls -la --time-style=full-iso kuyruk/tur3-v2.*
[ -f kuyruk/tur3-v2.jsonl ] || dur "kuyruk dosyasi yok"
python ../SK/kuyruk.py --kok . liste

# 7) kuyruk (tek asama: 3; --kademeli beklenti dosyasini zorunlu kilar, ara kapi yok)
echo "KUYRUK_BASLADI $(date -u +%FT%TZ)"
python ../SK/kuyruk.py --kok . kos $AD --kademeli; KUYRUK_RC=$?; echo KUYRUK_RC=$KUYRUK_RC
cat runs/kuyruklar/$AD.KUYRUK.done 2>/dev/null | head -20

# 8) log denetimi (onbellek/img/lr sabit/test_ yok) + beklenti asama 3 (tek asamali kuyrukta kapi burada)
python scripts/tur3_birim_kontrol.py --kuyruk-log $AD > sonuclar/$AD-log-denetim.txt 2>&1; echo LOGDENETIM_RC=$?
grep -E "^\[KALDI\]|tur3-birim\]" sonuclar/$AD-log-denetim.txt
python ../SK/beklenti_kontrol.py --kok . --kuyruk $AD --asama 3 > /content/isic34/beklenti3_$AD.txt 2>&1; echo BEKLENTI3_RC=$?
head -5 /content/isic34/beklenti3_$AD.txt
grep -rl '"test_' runs/*/metrics.json 2>/dev/null | head -3; echo "TEST_ANAHTAR_DOSYA=$(grep -rl '"test_' runs/*/metrics.json 2>/dev/null | wc -l)"

# 9) paket (runs ckpt haric; kuyruk, sonuclar, env) + Drive
python scripts/runs_paketle.py --kok . --cikti $OUT --sadece-kuyruk $AD
cp sonuclar/beklenti-$AD-asama*.md $OUT/ 2>/dev/null
ls -la $OUT
( senkron ); [ -d /content/drive/MyDrive ] && cp -u $OUT/* $SYNC/ 2>/dev/null; kill $SENKRON_PID 2>/dev/null
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
