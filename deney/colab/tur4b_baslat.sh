#!/bin/bash
# K4 tur 4b (ebeveyn K; SIRALAMA Tur 4 'yurutme sirasi' 4. madde): kuyruk tur4b — TEK ASAMA (3), kartlarin TAM asamasi:
#   H09 h09-metadata-fuzyon s0,s1,s2 -> H10 h10-rrc-olcek-0255 s0,s1,s2   (6; ebeveyn K ile ayni seed kumesi, M5)
# Tek asamali gerekcesi: duman/on-ucus kapilari tur4a'da gecildi; kapi (b) tur4a ile tur4b ARASINDA uygulanir
#   (kuyruk/tur4b.beklenti.json). AD ortam degiskeni ile:
#   AD=tur4b-h09 / AD=tur4b-h10 : on-ucus kapisinda (tur4_ikincil 'ON-UCUS KAPISI: OLDUR') dusen kart haric tek kart
#   AD=tur4y-b                  : kapi (b) TETIKLENDIYSE yedek mod (ebeveyn H05): H09-384 duman -> on-ucus -> tam (kademeli)
# On kosul: tur4_ikincil.py --bolum kapi 'EBEVEYN K' (tur4b*) / 'YEDEK MOD' (tur4y-b) demeli; Colab'da hesaplanamazsa
#   (eski VM runs'i yok) sef yerelde hesaplar ve KAPI_ONAY=1 ile baslatir.
# Idempotent / yeni VM yolu tur4a_baslat.sh ile ayni (veri_indir -> 5 WS paketi -> timm -> onbellek_384).
# Yukle (yeni VM): /content/{veri_indir.py, isic34_ws_paket.zip, _tur1.zip, _tur2.zip, _tur3.zip, _tur4.zip, tur4b_baslat.sh}
#       (ayni VM): /content/{tur4b_baslat.sh} (+ isic34_ws_paket_tur4.zip zararsiz)
# Baslat: tmux new -d -s tur4b 'bash /content/tur4b_baslat.sh > /content/tur4b.log 2>&1'
#         (tek kart: tmux new -d -s tur4b 'AD=tur4b-h10 bash /content/tur4b_baslat.sh > /content/tur4b-h10.log 2>&1')
# Drive: drive.mount('/content/drive') notebook'ta onceden yapilmis olmali (yoksa senkron sessizce atlanir).
# Ayni GPU'da iki egitim ESZAMANLI kosmaz: bu VM'de canli herhangi bir kuyruk (tur3b, tur4a dahil) varsa betik durur.
set -x
AD=${AD:-tur4b}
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
echo "TUR4B_BASLADI AD=$AD $(date -u +%FT%TZ)"
case "$AD" in tur4b|tur4b-h09|tur4b-h10|tur4y-b) ;; *) dur "bu betik yalniz tur4b / tur4b-h09 / tur4b-h10 / tur4y-b kosar (AD=$AD)";; esac
nvidia-smi --query-gpu=name,memory.total --format=csv

# 0) bu VM'de canli baska kuyruk var mi? (tur3b dahil; ayni GPU'da iki egitim ayni anda kosmaz)
if [ -d $WSD/runs/kuyruklar ]; then
  CANLI=$(python - <<'PYEOF'
import json, os, glob
c = []
for b in glob.glob("/content/isic34/WS/runs/kuyruklar/*.baslat.json"):
    ad = os.path.basename(b)[: -len(".baslat.json")]
    if os.path.exists(b.replace(".baslat.json", ".KUYRUK.done")):
        continue
    try:
        pid = int(json.load(open(b)).get("pid", 0)); os.kill(pid, 0); c.append(f"{ad}(pid {pid})")
    except Exception:
        pass
print(" ".join(c))
PYEOF
)
  [ -n "$CANLI" ] && dur "canli kuyruk: $CANLI — bitmesini bekle"
fi
pgrep -f "kuyruk.py --kok . kos" >/dev/null && dur "canli kuyruk.py kos sureci var (pgrep)"

# 1) veri (SHA256 dogrulamali). Rapor 11/11 hatasiz ve veri klasoru varsa atlanir; aksi halde veri_indir (idempotent).
VERI_HAZIR=$(python - <<'PYEOF'
import json, os
p = "/content/isic34/data/raw/indirme_raporu.json"
try:
    r = json.load(open(p, encoding="utf-8"))["dosyalar"]
    ok = len(r) >= 11 and all(not d.get("hata") and d.get("sha256_eslesme") is not False for d in r) \
         and os.path.isdir("/content/isic34/data/isic2018/ISIC2018_Task3_Training_Input")
except Exception:
    ok = False
print(1 if ok else 0)
PYEOF
)
if [ "$VERI_HAZIR" = "1" ]; then echo "VERI hazir — atlandi"; else
  python /content/veri_indir.py --hedef /content/isic34/data; VERI_RC=$?; echo VERI_RC=$VERI_RC
  [ $VERI_RC -eq 0 ] || dur "veri_indir rc=$VERI_RC"
fi

# 2) WS: yoksa taban + tur1 + tur2 + tur3 + tur4 sirayla; varsa yalniz tur4 paketi uzerine (runs/ dokunulmaz)
if [ ! -d $WSD ]; then
  for z in isic34_ws_paket.zip isic34_ws_paket_tur1.zip isic34_ws_paket_tur2.zip isic34_ws_paket_tur3.zip isic34_ws_paket_tur4.zip; do
    [ -f $z ] || dur "$z yok (yeni VM: 5 paket gerekli)"
    unzip -q -o $z -d /content || dur "unzip $z"
  done
elif [ -f isic34_ws_paket_tur4.zip ]; then
  echo "WS mevcut — tur4 paketi uzerine aciliyor"
  unzip -q -o isic34_ws_paket_tur4.zip -d /content || dur "unzip tur4"
else
  [ -f $WSD/scripts/tur4_kuyruk_olustur.py ] || dur "WS'de tur4 dosyalari yok ve isic34_ws_paket_tur4.zip yok"
  echo "WS mevcut ve tur4 dosyalari acik — paket adimi atlandi"
fi

# 3) timm pin (kuruluysa atla) + sklearn (metadata-tek teshis)
python -c "import timm; assert timm.__version__ == '1.0.31'" 2>/dev/null || pip install -q timm==1.0.31 || dur "pip"
python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn || dur "pip sklearn"
cd $WSD
pip freeze > env/requirements-colab-$AD.lock

# 4) onbellekler (onbellek_olustur.py idempotent). tur4'un butun kollari onbellek_384; onbellek_256 yalniz birim kontrol K5
#    (256 korumasi) icin — yoksa uretilmez (K5'in 256 alt testleri atlanir).
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB384 --kisa-kenar 384 --isci 2; R2=$?; echo ONBELLEK384_RC=$R2
[ $R2 -eq 0 ] || dur "onbellek_384 rc=$R2"
mkdir -p sonuclar/onbellek-$AD
cp $OB384/onbellek.json sonuclar/onbellek-$AD/onbellek_384.json
python -c "import json;m=json.load(open('$OB384/onbellek.json'));print('ONBELLEK384', m['kisa_kenar'], m['boyut_wh'], m['n'], m['tamam'], m.get('olusturma'), m['split_sha256'])"
df -h /content | tail -1; free -g | head -2

# 5) birim kontrol (yeni VM'de K0b/K4d ATLANDI beklenir). KALDI -> kuyruk BASLAMAZ.
python scripts/tur4_birim_kontrol.py --onbellek $OB256 --onbellek-384 $OB384 > sonuclar/$AD-birim-kontrol-colab.txt 2>&1; BIRIM_RC=$?
grep -E "^\[(KALDI|ATLANDI)\]|tur4-birim\]" sonuclar/$AD-birim-kontrol-colab.txt; echo BIRIM_RC=$BIRIM_RC
[ $BIRIM_RC -eq 0 ] || dur "birim kontrol rc=$BIRIM_RC"

# 6) on kosul: ebeveyn kapisi (a)+(b) (SIRALAMA Tur 4: kartlarin tam asamasindan ONCE)
if [ "${KAPI_ONAY:-0}" != "1" ]; then
  python scripts/tur4_ikincil.py --bolum kapi --cikti sonuclar/tur4-kapi-$AD.csv > sonuclar/tur4-kapi-$AD.txt 2>&1
  grep -E "^\| kapi" sonuclar/tur4-kapi-$AD.txt
  if [ "$AD" = "tur4y-b" ]; then
    grep -q "^| kapi | ebeveyn | - | YEDEK MOD" sonuclar/tur4-kapi-$AD.txt || dur "tur4y-b yalniz kapi YEDEK MOD iken (ya da KAPI_ONAY=1)"
  else
    grep -q "^| kapi | ebeveyn | - | YEDEK MOD" sonuclar/tur4-kapi-$AD.txt && dur "kapi YEDEK MOD -> AD=tur4y-b ile baslat"
    grep -q "^| kapi | ebeveyn | - | EBEVEYN K" sonuclar/tur4-kapi-$AD.txt || dur "kapi (b) Colab'da hesaplanamadi — yerelde hesaplayip KAPI_ONAY=1 ile baslat"
  fi
fi

# 7) kuyruk dosyasi (paketteki ile ayni yollar -> 'zaten ayni', dokunulmaz; beklenti dosyasi ondan ONCE yazildi)
python scripts/tur4_kuyruk_olustur.py --kok . --sk ../SK --ad $AD --veri-kok $VERI --onbellek-384 $OB384 | tail -2
[ ${PIPESTATUS[0]} -eq 0 ] || dur "tur4_kuyruk_olustur $AD"
python ../SK/kuyruk.py --kok . liste | grep -E "tur3b|tur4"

# 8) kuyruk (tur4b*: tek asama 3 — --kademeli beklenti dosyasini zorunlu kilar, ara kapi yok; tur4y-b: kademeli 1->2->3)
echo "KUYRUK_BASLADI $(date -u +%FT%TZ)"
python ../SK/kuyruk.py --kok . kos $AD --kademeli; KUYRUK_RC=$?; echo KUYRUK_RC=$KUYRUK_RC
cat runs/kuyruklar/$AD.KUYRUK.done 2>/dev/null | head -20
[ $KUYRUK_RC -eq 3 ] && echo "KUYRUK_DURDU: beklenti kapisi ihlali — sonuclar/beklenti-$AD-asama*.md"

# 9) log denetimi (kart 'Ek denetim' maddeleri) + beklenti asama 3 (son asama: kapi degil, kayit) + test_ grep
python scripts/tur4_birim_kontrol.py --kuyruk-log $AD > sonuclar/$AD-log-denetim.txt 2>&1; echo LOGDENETIM_RC=$?
grep -E "^\[KALDI\]|tur4-birim\]" sonuclar/$AD-log-denetim.txt
python ../SK/beklenti_kontrol.py --kok . --kuyruk $AD --asama 3 > /content/isic34/beklenti3_$AD.txt 2>&1; echo BEKLENTI3_RC=$?
head -5 /content/isic34/beklenti3_$AD.txt
grep -rl '"test_' runs/*/metrics.json 2>/dev/null | head -3; echo "TEST_ANAHTAR_DOSYA=$(grep -rl '"test_' runs/*/metrics.json 2>/dev/null | wc -l)"

# 10) ikincil (mekanik; eksik referanslara toleransli — bu VM'de tur1/tur2 runs'i yoksa ilgili satirlar BEKLENIYOR)
YEDEK=""; [ "$AD" = "tur4y-b" ] && YEDEK="--yedek"
python scripts/tur4_ikincil.py $YEDEK --cikti sonuclar/tur4-ikincil-$AD.csv > sonuclar/tur4-ikincil-$AD.txt 2>&1; echo IKINCIL_RC=$?
grep -E "^\| (kapi|kart|adalet|guc|butce)" sonuclar/tur4-ikincil-$AD.txt

# 11) paket (runs ckpt haric; kuyruk, sonuclar, env) + Drive
python scripts/runs_paketle.py --kok . --cikti $OUT --sadece-kuyruk $AD
cp sonuclar/beklenti-$AD-asama*.md $OUT/ 2>/dev/null
ls -la $OUT
( senkron ); [ -d /content/drive/MyDrive ] && cp -u $OUT/* $SYNC/ 2>/dev/null; kill $SENKRON_PID 2>/dev/null
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
