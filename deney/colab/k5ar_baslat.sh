#!/bin/bash
# K5 ablasyon kuyrugu k5a (val; test'ten ONCE; sonuclar/k5-protokol.md §3). tur4a_baslat.sh turevi.
#   asama 1 duman  : B384-meta baseline-onbellek384-meta, H09@K h09-metadata-fuzyon (s0)                               (2)
#   asama 2 on-ucus: ebeveyn-b384-onucus s0,s1 + ebeveyn-k-onucus s0,s1 (referans, once) + B384-meta / H09@K s0,s1     (8)
#   asama 3 tam    : B384-meta s0,s1,s2 -> H09@K s0,s1,s2                                                               (6)
# AD=k5a-v2 : k5a asama-1/2 kapisinda durur VE sef teshis sonrasi devam karari verirse yalniz asama 3 (beklentisi hazir).
# Kuyruk sonrasi (ayni VM, GPU, egitimsiz): konum-maskeli degerlendirme (yeni metadata'li kosumlar) + GPU val yeniden-uretimi
#   (cuda+amp; egitimdeki degerlendirmeyle ayni sayisal yol -> <=1e-6 beklenir) + ckpt zip'i (K5 testi icin ZORUNLU).
# Idempotent: ayni VM'de veri / WS / onbellek_384 hazirsa atlanir; yeni VM'de bastan kurar (veri_indir -> WS paket(ler)i ->
#   timm==1.0.31 -> onbellek_384). isic34_ws_paket_k5.zip TAM anlik goruntudur (colab_paket.py) — tek basina yeterli;
#   eski paketler /content'te varsa once sirayla acilir (zarari yok).
# Yukle (yeni VM): /content/{veri_indir.py, isic34_ws_paket_k5.zip, k5a_baslat.sh}
#       (ayni VM): /content/{isic34_ws_paket_k5.zip, k5a_baslat.sh}
# Baslat: tmux new -d -s k5a 'bash /content/k5a_baslat.sh > /content/k5a.log 2>&1'
# Drive: drive.mount('/content/drive') notebook'ta onceden yapilmis olmali (yoksa senkron sessizce atlanir).
# Ayni GPU'da iki egitim ESZAMANLI kosmaz: bu VM'de canli herhangi bir kuyruk varsa betik durur.
# KILIT: bu betik test.csv'ye / test goruntulerine DOKUNMAZ (paket test.csv icermez; k5_test_degerlendir yalniz --split val).
set -x
AD=k5a-r
LOG=/content/$AD.log
SYNC=/content/drive/MyDrive/isic34_sync_$AD
VERI=/content/isic34/data/isic2018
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
echo "K5A_BASLADI AD=$AD $(date -u +%FT%TZ)"
case "$AD" in k5a|k5a-v2|k5a-r) ;; *) dur "bu betik yalniz k5a / k5a-v2 kosar (AD=$AD)";; esac
nvidia-smi --query-gpu=name,memory.total --format=csv

# 0) bu VM'de canli baska kuyruk var mi?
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

# 1) veri (SHA256 dogrulamali; idempotent)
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

# 2) WS: yoksa (eski paketler varsa sirayla) + k5 paketi; varsa yalniz k5 paketi uzerine (runs/ dokunulmaz)
if [ ! -d $WSD ]; then
  for z in isic34_ws_paket.zip isic34_ws_paket_tur1.zip isic34_ws_paket_tur2.zip isic34_ws_paket_tur3.zip isic34_ws_paket_tur4.zip; do
    [ -f $z ] && { unzip -q -o $z -d /content || dur "unzip $z"; }
  done
  [ -f isic34_ws_paket_k5.zip ] || dur "isic34_ws_paket_k5.zip yok"
  unzip -q -o isic34_ws_paket_k5.zip -d /content || dur "unzip k5"
elif [ -f isic34_ws_paket_k5.zip ]; then
  echo "WS mevcut — k5 paketi uzerine aciliyor"
  unzip -q -o isic34_ws_paket_k5.zip -d /content || dur "unzip k5"
else
  [ -f $WSD/scripts/k5_kuyruk_olustur.py ] || dur "WS'de k5 dosyalari yok ve isic34_ws_paket_k5.zip yok"
  echo "WS mevcut ve k5 dosyalari acik — paket adimi atlandi"
fi
cp /content/k5_test_degerlendir.py /content/k5_birim_kontrol.py $WSD/scripts/ || dur "duzeltilmis betikler"; grep -c SAPMA-1 $WSD/scripts/k5_test_degerlendir.py
[ -f $WSD/data/splits/test.csv ] && echo "UYARI: WS'de test.csv VAR — bu betik onu okumaz (kilit)"

# 3) timm pin + sklearn
python -c "import timm; assert timm.__version__ == '1.0.31'" 2>/dev/null || pip install -q timm==1.0.31 || dur "pip"
python -c "import sklearn" 2>/dev/null || pip install -q scikit-learn || dur "pip sklearn"
cd $WSD
pip freeze > env/requirements-colab-$AD.lock

# 4) onbellek_384 (idempotent; k5a'nin butun kollari)
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB384 --kisa-kenar 384 --isci 2; R2=$?; echo ONBELLEK384_RC=$R2
[ $R2 -eq 0 ] || dur "onbellek_384 rc=$R2"
mkdir -p sonuclar/onbellek-$AD
cp $OB384/onbellek.json sonuclar/onbellek-$AD/onbellek_384.json
python -c "import json;m=json.load(open('$OB384/onbellek.json'));print('ONBELLEK384', m['kisa_kenar'], m['boyut_wh'], m['n'], m['tamam'], m.get('olusturma'), m['split_sha256'])"
df -h /content | tail -1; free -g | head -2

# 5) birim kontrol (Colab: yerel ckpt'ye bagli alt testler ATLANDI beklenir). KALDI -> kuyruk BASLAMAZ.
python scripts/k5_birim_kontrol.py --onbellek-384 $OB384 > sonuclar/$AD-birim-kontrol-colab.txt 2>&1; BIRIM_RC=$?
grep -E "^\[(KALDI|ATLANDI)\]|k5-birim\]" sonuclar/$AD-birim-kontrol-colab.txt; echo BIRIM_RC=$BIRIM_RC
[ $BIRIM_RC -eq 0 ] || dur "birim kontrol rc=$BIRIM_RC"

# 5b) GPU val yeniden-uretimi — K5 test boru hattinin kaniti (k5-protokol §4 on-kosulu; egitimsiz, ~3 dk). Paket varsa:
#     /content/isic34_k5_dogrulama_ckpt.zip = runs/{baseline s0, K s0, H09-384 s0} (+ckpt). onbellek_256 baseline icin uretilir.
if [ -f /content/isic34_k5_dogrulama_ckpt.zip ]; then
  unzip -q -n /content/isic34_k5_dogrulama_ckpt.zip -d /content || dur "unzip dogrulama ckpt"
  python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti /content/isic34/data/onbellek_256 --kisa-kenar 256 --isci 2; echo ONBELLEK256_RC=$?
  for G in onbellek jpeg; do
    python scripts/k5_test_degerlendir.py degerlendir --cihaz cuda --goruntu $G --split val \
      --kaynak 20261201-133702_baseline_s0 20261203-002821_h05-abl-a-onbellek384-img224_s0 20261203-091024_h09-metadata-fuzyon-384_s0 \
      --onbellek-256 /content/isic34/data/onbellek_256 --onbellek-384 $OB384 --veri-kok $VERI \
      --cikti sonuclar/k5-val-yeniden-uretim-gpu.csv; echo GPU_VALYENIDEN_${G}_RC=$?
  done
  python scripts/k5_birim_kontrol.py --onbellek-384 $OB384 --onbellek-256 /content/isic34/data/onbellek_256 2>&1 | grep -E "K3a|K3b|k5-birim\]"
else
  echo "UYARI: isic34_k5_dogrulama_ckpt.zip yok — GPU val yeniden-uretimi atlandi (test oncesi sef ayrica kosmali)"
fi

# 6) kuyruk dosyasi (paketteki ile ayni yollar -> 'zaten ayni', dokunulmaz; beklenti ondan ONCE yazildi)
cp /content/k5a-r.beklenti.json kuyruk/ && sleep 2 && cp /content/k5a-r.jsonl kuyruk/; echo KUYRUK_DOSYA_RC=$?
[ -f kuyruk/k5a-r.jsonl ] || dur "k5a-r kuyruk dosyasi"
ls -l --time-style=full-iso kuyruk/$AD.*
python ../SK/kuyruk.py --kok . liste | grep -E "k5a|tur4"

# 7) kademeli kuyruk: asama 1 -> kapi -> asama 2 (+ referanslar) -> kapi -> asama 3
echo "KUYRUK_BASLADI $(date -u +%FT%TZ)"
python ../SK/kuyruk.py --kok . kos $AD --kademeli; KUYRUK_RC=$?; echo KUYRUK_RC=$KUYRUK_RC
cat runs/kuyruklar/$AD.KUYRUK.done 2>/dev/null | head -20
[ $KUYRUK_RC -eq 3 ] && echo "KUYRUK_DURDU: beklenti kapisi ihlali — sonuclar/beklenti-$AD-asama*.md; teshis sonrasi AD=k5a-v2"

# 8) log denetimi + beklenti asama 3 (kayit) + test_ grep
python scripts/k5_birim_kontrol.py --kuyruk-log $AD > sonuclar/$AD-log-denetim.txt 2>&1; echo LOGDENETIM_RC=$?
grep -E "^\[KALDI\]|k5-birim\]" sonuclar/$AD-log-denetim.txt
python ../SK/beklenti_kontrol.py --kok . --kuyruk $AD --asama 3 > /content/isic34/beklenti3_$AD.txt 2>&1; echo BEKLENTI3_RC=$?
head -5 /content/isic34/beklenti3_$AD.txt
echo "TEST_ANAHTAR_DOSYA=$(grep -l '"test_' runs/*/metrics.json 2>/dev/null | wc -l)"

# 9) egitimsiz GPU degerlendirmeleri (val; test'e dokunmaz): konum-maskeli + val yeniden-uretimi (cuda+amp, onbellek ve jpeg yolu)
YENI=$(python - <<'PYEOF'
import json, glob, os
out = []
for d in sorted(glob.glob("runs/*/")):
    try:
        c = json.load(open(d + "config.json")); dn = json.load(open(d + ".done"))
    except Exception:
        continue
    if c.get("kuyruk") in ("k5a", "k5a-v2", "k5a-r") and int(c.get("asama", 3)) == 3 and dn.get("rc") == 0 \
            and os.path.exists(d + "ckpt/best.pt"):
        out.append(c["run_id"])
print(" ".join(out))
PYEOF
)
echo "YENI_TAM_KOSUMLAR=$YENI"
H09Y=""; for r in 20261203-091024_h09-metadata-fuzyon-384_s0 20261203-100713_h09-metadata-fuzyon-384_s1 20261203-123538_h09-metadata-fuzyon-384_s2; do
  [ -f runs/$r/ckpt/best.pt ] && H09Y="$H09Y $r"; done   # dogrulama paketinden (varsa)
if [ -n "$YENI$H09Y" ]; then
  python scripts/k5_konum_maskeli.py --cihaz cuda --onbellek-384 $OB384 --veri-kok $VERI --kaynak $H09Y $YENI --cikti sonuclar/k5-konum-maskeli-$AD-gpu.csv; echo KONUM_RC=$?
fi
if [ -n "$YENI" ]; then
  python scripts/k5_test_degerlendir.py degerlendir --cihaz cuda --kaynak $YENI --split val --goruntu onbellek \
     --onbellek-384 $OB384 --veri-kok $VERI --cikti sonuclar/k5-val-yeniden-uretim-$AD-gpu.csv; echo VALYENIDEN_RC=$?
  ILK=$(echo $YENI | cut -d' ' -f1)
  python scripts/k5_test_degerlendir.py degerlendir --cihaz cuda --kaynak $ILK --split val --goruntu jpeg \
     --onbellek-384 $OB384 --veri-kok $VERI --cikti sonuclar/k5-val-yeniden-uretim-$AD-gpu.csv; echo VALJPEG_RC=$?
fi

# 10) paket (runs ckpt haric + AYRI ckpt zip'i: K5 testi icin gerekli) + Drive
python scripts/runs_paketle.py --kok . --cikti $OUT --sadece-kuyruk $AD --ckpt
cp sonuclar/beklenti-$AD-asama*.md $OUT/ 2>/dev/null
ls -la $OUT
( senkron ); [ -d /content/drive/MyDrive ] && cp -u $OUT/* $SYNC/ 2>/dev/null; kill $SENKRON_PID 2>/dev/null
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
