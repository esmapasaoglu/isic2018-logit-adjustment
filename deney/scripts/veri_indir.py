#!/usr/bin/env python
"""ISIC 2018 Task 3 + HAM10000 metadata -- programatik, idempotent indirme ve dogrulama.

Kullanim (yerel ya da Colab):
    python veri_indir.py --hedef /content/data            # indir + dogrula + ac
    python veri_indir.py --hedef WS/data --test-gt-yok     # test GT'yi indirme
    python veri_indir.py --hedef WS/data --sadece-dogrula  # indirmeden yalniz hash kontrolu

Cikti duzeni:
    <hedef>/raw/        indirilen zip/csv dosyalari (degistirilmez)
    <hedef>/isic2018/   zip'lerin acilmis hali (+ .acildi_<zip>.ok isaret dosyalari)

Dogrulama katmanlari (her dosya icin):
  1. Boyut == resmi sunucunun Content-Length degeri (asagida sabitlendi, 2026-12-01).
  2. Resmi sunucu hash'i:
       - ISIC S3: ETag. Tek parcali yuklemede ETag = MD5; cok parcalida
         md5(concat(md5(parca_i))) + "-N" (parca boyu 50 MiB'de dogrulandi).
       - Harvard Dataverse: API'nin yayinladigi MD5.
  3. SHA256 == bu dosyada sabitlenmis deger (K2'de yerelde olculdu; Colab bununla dogrular).
Herhangi biri uyusmazsa dosya .bozuk uzantisiyla kenara alinir ve betik hata koduyla cikar.

Bagimlilik: yalniz Python standart kutuphanesi + requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

ISIC = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
# Not: eski adres https://isic-challenge-data.s3.amazonaws.com/2018/<dosya> artik ~400 baytlik
# bir HTML "moved" sayfasi donduruyor (2026-12-01'de dogrulandi) -> yeni adres kullanilir.
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/{id}?format=original"

MiB = 1024 * 1024

# ad, url, boyut (bayt), sunucu hash turu, sunucu hash degeri, sha256 (sabitlenmis), zip mi, test_gt mi
DOSYALAR = [
    dict(ad="ISIC2018_Task3_Training_Input.zip", url=ISIC + "ISIC2018_Task3_Training_Input.zip",
         boyut=2771732744, tur="s3etag", sunucu="9b312b624f6fac8bc3b8356e6cc68d75-53",
         sha256=None, zip=True, test_gt=False),
    dict(ad="ISIC2018_Task3_Training_GroundTruth.zip", url=ISIC + "ISIC2018_Task3_Training_GroundTruth.zip",
         boyut=36681, tur="s3etag", sunucu="8302427e4ce0c107559531b9f444abe9",
         sha256=None, zip=True, test_gt=False),
    dict(ad="ISIC2018_Task3_Training_LesionGroupings.csv", url=ISIC + "ISIC2018_Task3_Training_LesionGroupings.csv",
         boyut=492996, tur="s3etag", sunucu="9517b6aa6902d6c27e234bac8279a64a",
         sha256=None, zip=False, test_gt=False),
    dict(ad="ISIC2018_Task3_Training_Supplement.csv", url=ISIC + "ISIC2018_Task3_Training_Supplement.csv",
         boyut=358193, tur="s3etag", sunucu="87c2eca78d6f9c1f95c5fa62bbf8cf14",
         sha256=None, zip=False, test_gt=False),
    dict(ad="ISIC2018_Task3_Validation_Input.zip", url=ISIC + "ISIC2018_Task3_Validation_Input.zip",
         boyut=53292381, tur="s3etag", sunucu="f626fc95af27e90ad49bea1fc5436696-2",
         sha256=None, zip=True, test_gt=False),
    dict(ad="ISIC2018_Task3_Validation_GroundTruth.zip", url=ISIC + "ISIC2018_Task3_Validation_GroundTruth.zip",
         boyut=7619, tur="s3etag", sunucu="1e5e1ce4872b0e0e3409b4657533606c",
         sha256=None, zip=True, test_gt=False),
    dict(ad="ISIC2018_Task3_Test_Input.zip", url=ISIC + "ISIC2018_Task3_Test_Input.zip",
         boyut=420586171, tur="s3etag", sunucu="4692ad660f5ded7adaac06621445d582-9",
         sha256=None, zip=True, test_gt=False),
    dict(ad="ISIC2018_Task3_Test_Supplement.csv", url=ISIC + "ISIC2018_Task3_Test_Supplement.csv",
         boyut=52519, tur="s3etag", sunucu="6277c4538a1490d422c2a64ce16f4eeb",
         sha256=None, zip=False, test_gt=False),
    dict(ad="ISIC2018_Task3_Test_GroundTruth.zip", url=ISIC + "ISIC2018_Task3_Test_GroundTruth.zip",
         boyut=12202, tur="s3etag", sunucu="8f569bac0205fa0f70575026e8c27223",
         sha256=None, zip=True, test_gt=True),
    # Harvard Dataverse doi:10.7910/DVN/DBW86T (HAM10000, surum 4.0) -- dosya id'leri API'den
    dict(ad="HAM10000_metadata.csv", url=DATAVERSE.format(id=4338392),
         boyut=690218, tur="md5", sunucu="8f85fb1aa29d80a2797247e434deb79d",
         sha256=None, zip=False, test_gt=False),
    dict(ad="Dataverse_ISIC2018_Task3_Test_GroundTruth.csv", url=DATAVERSE.format(id=6924466),
         boyut=108383, tur="md5", sunucu="2b5663aacc9644740f27e355cf7f369a",
         sha256=None, zip=False, test_gt=True),
]

# K2'de olculen SHA256'lar (2026-12-01, yerel; once sunucu hash'i ile dogrulandi). Colab bunlarla dogrular.
SHA256 = {
    "ISIC2018_Task3_Training_GroundTruth.zip":
        "33e8d4f1eac869facaaf309d2c04be0faedbe0dc0402d887c12326322cf72339",
    "ISIC2018_Task3_Training_LesionGroupings.csv":
        "b0352393dc54843e39a7c108781c54cc8a0ef282240330ac239a88c46ea0cc0f",
    "ISIC2018_Task3_Training_Supplement.csv":
        "b22643055840ee031a98e797f49542ef369aa2f03799a523d90c8404870bf299",
    "ISIC2018_Task3_Validation_GroundTruth.zip":
        "de4a775ef3ed0b041712f8d89e8f35e5d74bbf4f51a378726bad03c4aeba472d",
    "ISIC2018_Task3_Test_Supplement.csv":
        "a64317b08f64f29daadde9431cb6cb64215ffa6ce31106243d076a8199b87428",
    "ISIC2018_Task3_Test_GroundTruth.zip":
        "461561de4d490b9f44bd6f2efd87046cd91ac7ee430ef8e97443c7c33b2912ce",
    "HAM10000_metadata.csv":
        "de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3",
    "Dataverse_ISIC2018_Task3_Test_GroundTruth.csv":
        "40ec93c1a1264586cd1a3b636b2fbc2c46c7c4c17eb5c05115939c045ffa7896",
    "ISIC2018_Task3_Training_Input.zip":
        "4151b6de5e31eb21586732d2dc0df047737501d5f5333cb52b071ad704364cc0",
    "ISIC2018_Task3_Validation_Input.zip":
        "a6517ff488d7ac46c799bfe39718ec9ea6bdab78283c6d75e468b511b1d469a8",
    "ISIC2018_Task3_Test_Input.zip":
        "aa90bd5308259bf5fdcc6048b09dd70416d527d1200e5148aef8ae94f8678b60",
}

PARCA_ADAYLARI = [5 * MiB, 8 * MiB, 16 * MiB, 25 * MiB, 50 * MiB, 64 * MiB, 100 * MiB]


def hashle(yol: Path, boyut: int, etag: str | None) -> dict:
    """Tek geciste sha256 + md5 + (gerekirse) cok-parcali ETag adaylari."""
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    adaylar = {}
    if etag and "-" in etag:
        n = int(etag.split("-")[1])
        for ps in PARCA_ADAYLARI:
            if -(-boyut // ps) == n:
                adaylar[ps] = {"ozetler": [], "cur": hashlib.md5(), "dolu": 0}
    with open(yol, "rb") as fh:
        while True:
            blok = fh.read(4 * MiB)
            if not blok:
                break
            sha.update(blok)
            md5.update(blok)
            for ps, a in adaylar.items():
                mv = memoryview(blok)
                while len(mv):
                    al = min(ps - a["dolu"], len(mv))
                    a["cur"].update(mv[:al])
                    a["dolu"] += al
                    mv = mv[al:]
                    if a["dolu"] == ps:
                        a["ozetler"].append(a["cur"].digest())
                        a["cur"], a["dolu"] = hashlib.md5(), 0
    sonuc = {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "etag_adaylari": {}}
    for ps, a in adaylar.items():
        oz = list(a["ozetler"])
        if a["dolu"]:
            oz.append(a["cur"].digest())
        sonuc["etag_adaylari"][ps] = hashlib.md5(b"".join(oz)).hexdigest() + f"-{len(oz)}"
    return sonuc


def dogrula(d: dict, yol: Path) -> tuple[bool, dict]:
    rapor = {"dosya": d["ad"], "url": d["url"], "boyut_olculen": yol.stat().st_size}
    if d["boyut"] is not None and rapor["boyut_olculen"] != d["boyut"]:
        rapor["hata"] = f"boyut {rapor['boyut_olculen']} != {d['boyut']}"
        return False, rapor
    h = hashle(yol, rapor["boyut_olculen"], d["sunucu"] if d["tur"] == "s3etag" else None)
    rapor.update(sha256=h["sha256"], md5=h["md5"])
    if d["tur"] == "md5" or "-" not in d["sunucu"]:
        rapor["sunucu_hash"] = f"{d['tur']}:{d['sunucu']}"
        rapor["sunucu_eslesme"] = h["md5"] == d["sunucu"]
    else:
        eslesen = [ps for ps, v in h["etag_adaylari"].items() if v == d["sunucu"]]
        rapor["sunucu_hash"] = f"s3etag:{d['sunucu']}"
        rapor["sunucu_eslesme"] = bool(eslesen)
        rapor["etag_parca_boyu"] = eslesen[0] if eslesen else None
    beklenen = d["sha256"] or SHA256.get(d["ad"])
    rapor["sha256_sabit"] = beklenen
    rapor["sha256_eslesme"] = None if beklenen is None else (beklenen == h["sha256"])
    ok = rapor["sunucu_eslesme"] and rapor["sha256_eslesme"] is not False
    if not ok:
        rapor["hata"] = "hash uyusmazligi"
    return ok, rapor


def indir(d: dict, yol: Path, deneme: int = 30) -> None:
    """Range ile kaldigi yerden devam eden indirme (.part dosyasi)."""
    part = yol.with_name(yol.name + ".part")
    oturum = requests.Session()
    oturum.headers["User-Agent"] = "veri-indir/1.0 (python-requests)"
    for i in range(deneme):
        mevcut = part.stat().st_size if part.exists() else 0
        if d["boyut"] is not None and mevcut == d["boyut"]:
            break
        bas = {"Range": f"bytes={mevcut}-"} if mevcut else {}
        try:
            with oturum.get(d["url"], headers=bas, stream=True, timeout=(30, 120),
                            allow_redirects=True) as r:
                if mevcut and r.status_code == 200:  # sunucu Range desteklemiyor -> bastan
                    mevcut = 0
                    part.unlink(missing_ok=True)
                elif r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code}")
                ctype = r.headers.get("Content-Type", "")
                if "text/html" in ctype and d["ad"].endswith((".zip", ".csv")):
                    raise IOError(f"beklenmeyen HTML yanit ({ctype}) -- URL tasinmis olabilir")
                with open(part, "ab" if mevcut else "wb") as fh:
                    t0, n0 = time.time(), 0
                    for blok in r.iter_content(chunk_size=1 * MiB):
                        fh.write(blok)
                        n0 += len(blok)
                        if time.time() - t0 > 30:
                            top = mevcut + n0
                            hedef = d["boyut"] or 0
                            yuzde = f"{100 * top / hedef:.1f}%" if hedef else "?"
                            print(f"  {d['ad']}: {top / MiB:.0f} MiB ({yuzde}) "
                                  f"{n0 / MiB / (time.time() - t0):.2f} MiB/s", flush=True)
                            t0, n0, mevcut = time.time(), 0, top
            if d["boyut"] is None or part.stat().st_size >= d["boyut"]:
                break
        except (requests.RequestException, IOError) as e:
            print(f"  ! {d['ad']} deneme {i + 1}/{deneme}: {e}", flush=True)
            time.sleep(min(60, 5 * (i + 1)))
    else:
        raise SystemExit(f"{d['ad']}: {deneme} denemede inmedi")
    part.replace(yol)


def parca_indir(url: str, yol: Path, bas: int, son: int, deneme: int = 40) -> None:
    """[bas, son] (dahil) bayt araligini yol'a indirir; kaldigi yerden devam eder."""
    hedef_boy = son - bas + 1
    oturum = requests.Session()
    oturum.headers["User-Agent"] = "veri-indir/1.0 (python-requests)"
    for i in range(deneme):
        mevcut = yol.stat().st_size if yol.exists() else 0
        if mevcut == hedef_boy:
            return
        if mevcut > hedef_boy:
            yol.unlink()
            continue
        try:
            with oturum.get(url, headers={"Range": f"bytes={bas + mevcut}-{son}"}, stream=True,
                            timeout=(30, 120)) as r:
                if r.status_code != 206:
                    raise IOError(f"HTTP {r.status_code} (Range desteklenmiyor?)")
                with open(yol, "ab") as fh:
                    for blok in r.iter_content(chunk_size=256 * 1024):
                        fh.write(blok)
        except (requests.RequestException, IOError) as e:
            print(f"  ! parca {yol.name} deneme {i + 1}/{deneme}: {e}", flush=True)
            time.sleep(min(60, 5 * (i + 1)))
    if yol.stat().st_size != hedef_boy:
        raise SystemExit(f"parca {yol} {deneme} denemede tamamlanmadi")


def paralel_indir(d: dict, yol: Path, baglanti: int, parca_boyu: int = 32 * MiB) -> None:
    """Sunucu baglanti basina hiz sinirliysa (ISIC S3 ~0.13 MiB/s/baglanti, 2026-12-01)
    dosyayi Range parcalarina bolup paralel indirir, sonra birlestirir. Idempotent/devam edebilir."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    klasor = yol.with_name(yol.name + ".parcalar")
    klasor.mkdir(exist_ok=True)
    araliklar = [(i, b, min(b + parca_boyu, d["boyut"]) - 1)
                 for i, b in enumerate(range(0, d["boyut"], parca_boyu))]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=baglanti) as ex:
        isler = {ex.submit(parca_indir, d["url"], klasor / f"{i:05d}", b, s): i for i, b, s in araliklar}
        for n, f in enumerate(as_completed(isler), 1):
            f.result()
            inen = sum(p.stat().st_size for p in klasor.iterdir())
            print(f"  {d['ad']}: parca {n}/{len(araliklar)}  {inen / MiB:.0f} MiB "
                  f"({100 * inen / d['boyut']:.1f}%)  {inen / MiB / max(1e-9, time.time() - t0):.2f} MiB/s (ort.)",
                  flush=True)
    part = yol.with_name(yol.name + ".part")
    with open(part, "wb") as fh:
        for i, _, _ in araliklar:
            with open(klasor / f"{i:05d}", "rb") as p:
                while True:
                    b = p.read(4 * MiB)
                    if not b:
                        break
                    fh.write(b)
    if part.stat().st_size != d["boyut"]:
        raise SystemExit(f"{d['ad']}: birlestirilen boyut {part.stat().st_size} != {d['boyut']}")
    part.replace(yol)
    # Windows'ta tarayici/indeksleyici kisa sureli tutamac tutabilir -> temizlik hatasi olumcul degil
    for _ in range(5):
        try:
            for p in klasor.iterdir():
                p.unlink()
            klasor.rmdir()
            break
        except OSError as e:
            print(f"  (temizlik ertelendi: {e})", flush=True)
            time.sleep(3)


def guvenli_ac(zip_yol: Path, hedef: Path) -> int:
    """Zip-slip korumali acma; acilan dosya sayisini dondurur."""
    hedef = hedef.resolve()
    n = 0
    with zipfile.ZipFile(zip_yol) as z:
        for uye in z.infolist():
            cikis = (hedef / uye.filename).resolve()
            if not str(cikis).startswith(str(hedef) + os.sep) and cikis != hedef:
                raise SystemExit(f"guvensiz zip yolu: {uye.filename}")
            if uye.is_dir():
                cikis.mkdir(parents=True, exist_ok=True)
                continue
            if cikis.exists() and cikis.stat().st_size == uye.file_size:
                n += 1
                continue
            cikis.parent.mkdir(parents=True, exist_ok=True)
            with z.open(uye) as kaynak, open(cikis, "wb") as hedef_fh:
                while True:
                    b = kaynak.read(4 * MiB)
                    if not b:
                        break
                    hedef_fh.write(b)
            n += 1
    return n


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hedef", required=True, help="veri kok klasoru (raw/ ve isic2018/ buraya)")
    ap.add_argument("--test-gt-yok", action="store_true", help="test ground truth dosyalarini atla")
    ap.add_argument("--sadece-dogrula", action="store_true", help="indirme yapma, mevcutlari dogrula")
    ap.add_argument("--acma", action="store_true", help="zip'leri acma")
    ap.add_argument("--baglanti", type=int, default=16,
                    help="buyuk dosyalar icin paralel Range baglantisi (1 = tek akis)")
    ap.add_argument("--dosya", nargs="*", help="yalniz bu dosya adlari (varsayilan: hepsi)")
    ap.add_argument("--rapor", default=None, help="JSON rapor yolu (varsayilan <hedef>/raw/indirme_raporu.json)")
    a = ap.parse_args()

    kok = Path(a.hedef)
    raw, acik = kok / "raw", kok / "isic2018"
    raw.mkdir(parents=True, exist_ok=True)
    acik.mkdir(parents=True, exist_ok=True)

    secili = [d for d in DOSYALAR if not (a.test_gt_yok and d["test_gt"])]
    if a.dosya:
        secili = [d for d in secili if d["ad"] in a.dosya]

    raporlar, hata = [], 0
    for d in secili:
        yol = raw / d["ad"]
        if not yol.exists():
            if a.sadece_dogrula:
                print(f"YOK  {d['ad']}")
                hata += 1
                continue
            print(f"INDIR {d['ad']} <- {d['url']}", flush=True)
            if d["boyut"] and d["boyut"] > 64 * MiB and a.baglanti > 1:
                paralel_indir(d, yol, a.baglanti)
            else:
                indir(d, yol)
        ok, rapor = dogrula(d, yol)
        raporlar.append(rapor)
        durum = "OK  " if ok else "HATA"
        print(f"{durum} {d['ad']} boyut={rapor['boyut_olculen']} sha256={rapor.get('sha256')} "
              f"sunucu={rapor.get('sunucu_eslesme')} sabit={rapor.get('sha256_eslesme')}", flush=True)
        if not ok:
            hata += 1
            yol.replace(yol.with_name(yol.name + ".bozuk"))
            continue
        if d["zip"] and not a.acma:
            isaret = acik / f".acildi_{d['ad']}.ok"
            if isaret.exists() and isaret.read_text().strip() == rapor["sha256"]:
                print(f"     acik (atlandi) {d['ad']}")
            else:
                n = guvenli_ac(yol, acik)
                isaret.write_text(rapor["sha256"])
                rapor["acilan_dosya"] = n
                print(f"     acildi {d['ad']}: {n} dosya", flush=True)

    rapor_yol = Path(a.rapor) if a.rapor else raw / "indirme_raporu.json"
    eski = {}
    if rapor_yol.exists():
        try:
            eski = {r["dosya"]: r for r in json.loads(rapor_yol.read_text(encoding="utf-8"))["dosyalar"]}
        except Exception:
            eski = {}
    for r in raporlar:
        eski[r["dosya"]] = r
    rapor_yol.write_text(json.dumps({"tarih": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "dosyalar": list(eski.values())}, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    print(f"rapor: {rapor_yol}  hata: {hata}")
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())
