#!/bin/bash
# K5 TEST ACILIS OTURUMU (tek acilis; sonuclar/k5-protokol.md §4 + SAPMA-1). Egitim YOK; GPU yalniz degerlendirme.
# Sira (her adim basarisizsa DURUR ve test ACILMAZ; kilit adimi 10'dan once test.csv'ye hic dokunulmaz):
#   0 canli kuyruk yok · 1 veri (Test_Input dahil; veri_indir idempotent) · 2 WS paketi (k5t) · 3 timm pin
#   4 onbellek_384 + onbellek_256 (R1 icin) · 5 Drive: MyDrive/isic34_k5_test/{runs,k5-protokol.md,k5-test-ckpt-listesi.csv}
#     -> WS (R2 on-denetimi: her dosyanin sha256'si listeyle esit) · 6 H09@K s2: kuyruk k5a-r'nin tamamlanan kosumu (WS/runs,
#     MyDrive/isic34_sync_k5a-r/runs ya da MyDrive/isic34_k5_test/runs; config'ten bulunur) -> WS + k5-test-ckpt-listesi-ek.csv
#   7 birim kontrol (rc 0) · 8 R1 BELIRLENIMCI (cuda+amp, cudnn.deterministic; onbellek ve jpeg) -> k5_test_degerlendir r1
#     KALDI -> DUR (test acilmaz) · 9 plan: 8 kol x s0-s2 = 24 birincil HAZIR olmali (+ ikincil s3,s4)
#   10 KILIT: test.csv MyDrive/isic34_k5_test/kilit/test.csv (ya da /content/test.csv) -> sha256 = 296ef236... (protokol §3 R3)
#      -> WS/data/splits/test.csv · 11 butun kaynaklar icin TEK test degerlendirmesi (kosum.py damgali, --kuyruk k5t,
#      '<varyant>-test' varyantlari, test_ anahtarlari; teknik hatada metrics yazilmamissa AYNI komut 1 kez — §4.7)
#   12 test_ hijyeni + k5_test_analiz.py (Holm, bootstrap) · 13 paket + Drive senkronu (MyDrive/isic34_sync_k5t)
# test.csv'yi oturuma koyma onerisi (sef, baslatmadan HEMEN once, yerelde; icerik acilmaz, yalniz kopya):
#     cp "<WS>/data/splits/test.csv" "G:/Drive'ım/isic34_k5_test/kilit/test.csv"     (Drive masaustu istemcisi buluta tasir)
#   Betik dosyayi yalniz adim 10'da, R1 gectikten SONRA okur; sha256 manifestle esit degilse DURUR.
# Yukle (yeni VM): /content/{veri_indir.py, isic34_ws_paket_k5t.zip, k5t_baslat.sh}; Drive notebook'ta mount edilmis olmali.
# Baslat: tmux new -d -s k5t 'bash /content/k5t_baslat.sh > /content/k5t.log 2>&1'
set -x
AD=k5t
LOG=/content/$AD.log
DRV=/content/drive/MyDrive
KAY=$DRV/isic34_k5_test
SYNC=$DRV/isic34_sync_$AD
VERI=/content/isic34/data/isic2018
OB384=/content/isic34/data/onbellek_384
OB256=/content/isic34/data/onbellek_256
OUT=/content/isic34/paket_out_$AD
WSD=/content/isic34/WS
TEST_SHA=296ef2363bbbf398d130494c49637bb2c3ef10aef62097323105657e9072e855
PROTOKOL_SHA=6ede2857a2b568181f7d25e60ba236a5c7fb9f7a76c8e239aec27c18a7481a3a   # SAPMA-1 dahil (2026-12-04); Ek eklenirse guncelle
R1CSV=sonuclar/k5-val-yeniden-uretim-k5t-gpu.csv
senkron() { [ -d $DRV ] || return 0; mkdir -p $SYNC; cd $WSD 2>/dev/null || return 0
  cp -ru runs sonuclar kuyruk env $SYNC/ 2>/dev/null; cp -u $LOG $SYNC/ 2>/dev/null; date -u +%FT%TZ > $SYNC/SON_SENKRON; }
( while true; do senkron; sleep 180; done ) &
SENKRON_PID=$!
dur() { echo "DURDU (TEST ACILMADI/YARIM): $1 $(date -u +%FT%TZ)"; ( senkron ); kill $SENKRON_PID 2>/dev/null; echo "HEPSI_BITTI (HATA: $1) $(date -u +%FT%TZ)"; exit 1; }
export PYTHONIOENCODING=utf-8 HF_HOME=/content/isic34/hf_cache
mkdir -p /content/isic34/data /content/isic34/hf_cache
cd /content
echo "K5T_BASLADI $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total --format=csv || dur "GPU yok"
[ -d $KAY/runs ] || dur "$KAY/runs yok (Drive mount? ckpt'ler G:/Drive'ım/isic34_k5_test altinda olmali)"

# 0) canli kuyruk (k5a-r dahil) bitmeden baslama
if [ -d $WSD/runs/kuyruklar ]; then
  CANLI=$(python - <<'PYEOF'
import json, os, glob
c = []
for b in glob.glob("/content/isic34/WS/runs/kuyruklar/*.baslat.json"):
    if os.path.exists(b.replace(".baslat.json", ".KUYRUK.done")):
        continue
    try:
        pid = int(json.load(open(b)).get("pid", 0)); os.kill(pid, 0); c.append(os.path.basename(b))
    except Exception:
        pass
print(" ".join(c))
PYEOF
)
  [ -n "$CANLI" ] && dur "canli kuyruk: $CANLI — bitmesini bekle"
fi
pgrep -f "kuyruk.py --kok . kos" >/dev/null && dur "canli kuyruk.py kos sureci var"

# 1) veri (Test_Input JPEG'leri dahil; SHA256 dogrulamali, idempotent)
VERI_HAZIR=$(python - <<'PYEOF'
import json, os
try:
    r = json.load(open("/content/isic34/data/raw/indirme_raporu.json", encoding="utf-8"))["dosyalar"]
    ok = len(r) >= 11 and all(not d.get("hata") and d.get("sha256_eslesme") is not False for d in r) \
         and os.path.isdir("/content/isic34/data/isic2018/ISIC2018_Task3_Training_Input") \
         and os.path.isdir("/content/isic34/data/isic2018/ISIC2018_Task3_Test_Input")
except Exception:
    ok = False
print(1 if ok else 0)
PYEOF
)
if [ "$VERI_HAZIR" = "1" ]; then echo "VERI hazir — atlandi"; else
  python /content/veri_indir.py --hedef /content/isic34/data; VERI_RC=$?; echo VERI_RC=$VERI_RC
  [ $VERI_RC -eq 0 ] || dur "veri_indir rc=$VERI_RC"
fi
echo "TEST_JPEG_SAYISI=$(ls $VERI/ISIC2018_Task3_Test_Input | grep -ci '\.jpg$')"   # yalniz dosya sayimi (1512 beklenir)

# 2) WS: k5t paketi (TAM anlik goruntu; guncel k5 betikleri). Mevcut WS'de uzerine acilir (runs/ dokunulmaz).
[ -f isic34_ws_paket_k5t.zip ] || dur "isic34_ws_paket_k5t.zip yok"
unzip -q -o isic34_ws_paket_k5t.zip -d /content || dur "unzip k5t"
[ -f $WSD/data/splits/test.csv ] && dur "WS'de test.csv kilit adimindan ONCE var — beklenmedik; elle incele"

# 3) timm pin + sklearn/scipy
python -c "import timm; assert timm.__version__ == '1.0.31'" 2>/dev/null || pip install -q timm==1.0.31 || dur "pip"
python -c "import sklearn, scipy" 2>/dev/null || pip install -q scikit-learn scipy || dur "pip sklearn/scipy"
cd $WSD
pip freeze > env/requirements-colab-$AD.lock

# 4) onbellekler (R1: baseline256 -> 256, K/H09 -> 384)
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB384 --kisa-kenar 384 --isci 2 || dur "onbellek_384"
python scripts/onbellek_olustur.py --veri-kok $VERI --splits data/splits --cikti $OB256 --kisa-kenar 256 --isci 2 || dur "onbellek_256"

# 5) Drive'dan kaynak kosumlar + protokol + liste; R2 on-denetimi
P_SHA=$(sha256sum $KAY/k5-protokol.md | cut -d' ' -f1)
[ "$P_SHA" = "$PROTOKOL_SHA" ] || dur "k5-protokol.md sha256 $P_SHA != beklenen $PROTOKOL_SHA (protokol degismis; sef guncellesin)"
cp $KAY/k5-protokol.md sonuclar/k5-protokol.md
cp $KAY/k5-test-ckpt-listesi.csv sonuclar/k5-test-ckpt-listesi.csv
mkdir -p runs; cp -rn $KAY/runs/* runs/ || dur "Drive runs kopyasi"
# 5b) DEVAM (VM kaybi sonrasi): onceki oturumun tamamlanmis -test kosumlari senkrondan geri alinir -> ayni kaynak ikinci kez
#     test edilmez (k5_test_degerlendir ikinci-acilis korumasi + adim 11 'basarili' denetimi). Ilk oturumda bos.
if ls -d $SYNC/runs/*-test_s* >/dev/null 2>&1; then
  echo "DEVAM: onceki k5t test kosumlari bulundu -> runs/"; cp -rn $SYNC/runs/*-test_s* runs/
  [ -f $SYNC/sonuclar/k5t-kilit-acilis.json ] && cp -n $SYNC/sonuclar/k5t-kilit-acilis.json sonuclar/
fi
python - <<'PYEOF' || dur "R2 on-denetimi (ckpt/dosya sha256 listeyle uyusmuyor)"
import csv, hashlib, sys
bad = 0
rows = list(csv.DictReader(open("sonuclar/k5-test-ckpt-listesi.csv", encoding="utf-8")))
for r in rows:
    p = f"runs/{r['kaynak_run_id']}/{r['dosya']}"
    try:
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    except FileNotFoundError:
        h = None
    if h != r["sha256"]:
        bad += 1; print("R2_UYUSMAZ", p, h and h[:12], r["sha256"][:12])
print(f"R2_ON_DENETIM dosya={len(rows)} uyusmaz={bad}")
sys.exit(1 if bad else 0)
PYEOF

# 6) H09@K s2 = kuyruk k5a-r'nin tamamlanan kosumu (config'ten)
python - <<'PYEOF' || dur "H09@K s2 (k5a-r) bulunamadi — protokol §4.1: k5a 6/6 tamamlanmadan test acilmaz"
import csv, glob, hashlib, json, os, shutil, sys
def oj(p):
    try: return json.load(open(p, encoding="utf-8"))
    except Exception: return {}
aday = []
for kok in ("runs", "/content/drive/MyDrive/isic34_sync_k5a-r/runs", "/content/drive/MyDrive/isic34_k5_test/runs"):
    for d in sorted(glob.glob(f"{kok}/*_h09-metadata-fuzyon_s2/")):
        c, dn, m = oj(d + "config.json"), oj(d + ".done"), oj(d + "metrics.json")
        if c.get("kuyruk") == "k5a-r" and c.get("varyant") == "h09-metadata-fuzyon" and str(c.get("seed")) == "2" \
                and int(c.get("asama", 0)) == 3 and dn.get("rc") == 0 and m.get("tam_protokol") == 1 \
                and os.path.exists(d + "ckpt/best.pt"):
            aday.append((kok, d.rstrip("/")))
ids = sorted({os.path.basename(d) for _, d in aday})
print("K5AR_ADAY", ids)
if len(ids) != 1:
    sys.exit(1)
rid = ids[0]
kaynak = [d for _, d in aday if os.path.basename(d) == rid][0]
if not os.path.isdir(f"runs/{rid}"):
    shutil.copytree(kaynak, f"runs/{rid}", ignore=shutil.ignore_patterns(".pid"))
h = hashlib.sha256(open(f"runs/{rid}/ckpt/best.pt", "rb").read()).hexdigest()
h0 = hashlib.sha256(open(f"{kaynak}/ckpt/best.pt", "rb").read()).hexdigest()
if h != h0:
    sys.exit(1)
with open("sonuclar/k5-test-ckpt-listesi-ek.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["kol", "varyant", "seed", "rol", "kaynak_run_id", "dosya", "sha256", "kaynak_yol"])
    w.writerow(["H09@K", "h09-metadata-fuzyon", "2", "birincil", rid, "ckpt/best.pt", h, kaynak])
print("H09K_S2", rid, h)
PYEOF

# 7) birim kontrol (KALDI -> dur)
python scripts/k5_birim_kontrol.py --onbellek-384 $OB384 --onbellek-256 $OB256 > sonuclar/$AD-birim-kontrol-colab.txt 2>&1; BR=$?
grep -E "^\[(KALDI|ATLANDI)\]|k5-birim\]" sonuclar/$AD-birim-kontrol-colab.txt; [ $BR -eq 0 ] || dur "birim kontrol rc=$BR"

# 8) R1 (SAPMA-1): belirlenimci GPU val yeniden-uretimi — GECMEZSE TEST ACILMAZ
rm -f $R1CSV
for G in onbellek jpeg; do
  python scripts/k5_test_degerlendir.py degerlendir --cihaz cuda --goruntu $G --split val --workers 2 \
    --kaynak 20261201-133702_baseline_s0 20261203-002821_h05-abl-a-onbellek384-img224_s0 20261203-091024_h09-metadata-fuzyon-384_s0 \
    --onbellek-256 $OB256 --onbellek-384 $OB384 --veri-kok $VERI --cikti $R1CSV; echo R1_${G}_DEGERLENDIR_RC=$?
done
python scripts/k5_test_degerlendir.py r1 --csv $R1CSV | tee sonuclar/$AD-R1.txt
[ ${PIPESTATUS[0]} -eq 0 ] || dur "R1 KALDI (SAPMA-1 olcutu) — test ACILMADI"

# 9) plan: 24 birincil HAZIR olmali
python scripts/k5_test_degerlendir.py plan --cihaz cuda --veri-kok $VERI --workers 2 --kuyruk $AD \
   --liste-csv sonuclar/$AD-plan.csv --yaz-sh sonuclar/$AD-komutlar.sh | grep -E "^\[plan\]" || dur "plan"
python - <<'PYEOF' || dur "plan eksik: birincil kaynak HAZIR degil"
import csv, sys
r = list(csv.DictReader(open("sonuclar/k5t-plan.csv", encoding="utf-8")))
b = [x for x in r if x["rol"] == "birincil"]; hz = [x for x in b if x["ckpt_var"] == "True"]
print(f"PLAN birincil {len(hz)}/{len(b)} HAZIR; toplam HAZIR {sum(x['ckpt_var'] == 'True' for x in r)}/{len(r)}")
sys.exit(0 if len(b) == 24 and len(hz) == 24 else 1)
PYEOF

# 10) KILIT ACILISI — test.csv yalniz burada oturuma girer
TSRC=""; for f in $KAY/kilit/test.csv /content/test.csv; do [ -f "$f" ] && { TSRC=$f; break; }; done
[ -n "$TSRC" ] || dur "test.csv yok ($KAY/kilit/test.csv ya da /content/test.csv)"
T_SHA=$(sha256sum "$TSRC" | cut -d' ' -f1)
[ "$T_SHA" = "$TEST_SHA" ] || dur "test.csv sha256 $T_SHA != manifest $TEST_SHA (R3)"
cp "$TSRC" data/splits/test.csv
python - <<PYEOF
import json, hashlib, datetime, os
f = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
z = datetime.datetime.utcnow().isoformat(timespec="seconds")
hedef = "sonuclar/k5t-kilit-acilis.json"   # ilk acilis kaydi ASLA uzerine yazilmaz; devam oturumu ayri kayit
if os.path.exists(hedef):
    hedef = "sonuclar/k5t-kilit-acilis-devam-" + z.replace(":", "") + ".json"
json.dump({"zaman_utc": z, "test_csv_sha256": "$T_SHA",
           "test_csv_kaynak": "$TSRC", "protokol_sha256": "$P_SHA", "r1_csv_sha256": f("$R1CSV"),
           "plan_sha256": f("sonuclar/k5t-komutlar.sh"), "not": "K5 tek acilis (k5-protokol §4, SAPMA-1)"},
          open(hedef, "w"), indent=1)
print("KILIT_KAYDI", hedef)
PYEOF
echo "KILIT_ACILDI $(date -u +%FT%TZ)"

# 11) tek test degerlendirmesi (sirayla; teknik hatada metrics yazilmamissa ayni komut 1 kez daha — §4.7)
python - <<'PYEOF'
import glob, json, os, re, subprocess
def basarili(v, s):
    for d in glob.glob(f"runs/*_{v}-test_s{s}/"):
        try:
            if json.load(open(d + ".done")).get("rc") == 0 and os.path.exists(d + "metrics.json"):
                return True
        except Exception:
            pass
    return False
def metrikli(v, s):
    return any(os.path.exists(d + "metrics.json") for d in glob.glob(f"runs/*_{v}-test_s{s}/"))
satirlar = [l for l in open("sonuclar/k5t-komutlar.sh", encoding="utf-8") if l.startswith("python ")]
ozet = []
for l in satirlar:
    v = re.search(r"--varyant (\S+)-test", l).group(1); s = re.search(r" --seed (\d+)", l).group(1)
    rc = subprocess.call(l, shell=True)
    if rc != 0 and not metrikli(v, s):
        print(f"YENIDEN (teknik hata, metrics yok; §4.7): {v} s{s}", flush=True)
        rc = subprocess.call(l, shell=True)
    ozet.append((v, s, rc, basarili(v, s)))
    print(f"TEST_KOSUM {v}-test s{s} rc={rc} basarili={ozet[-1][3]}", flush=True)
print(f"TEST_OZET basarili {sum(o[3] for o in ozet)}/{len(ozet)}")
PYEOF
python ../SK/kosum.py --kok . durum | grep -- "-test_s" | head -40

# 12) hijyen + karar istatistigi
echo "TEST_ANAHTAR_TEST_DISI=$(for f in runs/*/metrics.json; do grep -q '"test_' $f && ! echo $f | grep -q -- '-test_s' && echo $f; done | wc -l)"
python scripts/k5_test_analiz.py --mod test --r1-csv $R1CSV | tee sonuclar/$AD-analiz-ozet.txt

# 13) paket (k5t kosumlari; ckpt yok) + Drive
python scripts/runs_paketle.py --kok . --cikti $OUT --sadece-kuyruk $AD
mkdir -p $OUT/sonuclar_k5t; cp sonuclar/k5-test-* sonuclar/$AD-* $R1CSV sonuclar/k5-test-ckpt-listesi-ek.csv $OUT/sonuclar_k5t/ 2>/dev/null
ls -la $OUT
( senkron ); [ -d $DRV ] && { mkdir -p $SYNC; cp -ru $OUT $SYNC/; }; kill $SENKRON_PID 2>/dev/null
echo "HEPSI_BITTI $(date -u +%FT%TZ)"
