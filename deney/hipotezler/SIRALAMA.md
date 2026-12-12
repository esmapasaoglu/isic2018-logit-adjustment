# Hipotez Sıralaması — Konu 3.4 ISIC 2018 T3 (K4)

*hipotez-tasarimcisi · tur 1 · 2026-12-01 · ebeveyn: `baseline` (val_bacc 0.6961 ± 0.0069, n=3) · kalan bütçe ≈ 59 GPU-saat / 6 tur*

## Tur 1 — açık kartlar (öncelik sırasıyla)

| Sıra | Kart | Aile | Tek değişiklik (rakip_kos kancası) | Hedef hata (hata-analizi) | Beklenen Δ val_bacc (kaynak) | Görülmemiş eşiği | P(TUT) tahmini | Maliyet | Skor = E[Δ]×P / GPU-saat |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **H01** | A5 — logit-ayarlı kayıp | `--loss la_tau1` (CE(z+log π)), yeni kayıp modülü `varyantlar/h01-la-kayip/` | Z1: →NV kaçışı 15.8 puan (%52); DF/BCC/AKIEC yüksek AUC–düşük recall | **+2.0 … +5.5** (ECL Tab.1 +2.0; Menon 2021 Tab.3; yerel post-hoc teşhis +5.4) | > +6.0 | ≈ 0.70 (İNCELE riski ≈ 0.20) | 1.1 GPU-saat; ~15 satır kod | 4.0 × 0.70 / 1.1 ≈ **2.5** |
| 2 | **H02** | A5 — ters-frekans ağırlıklı CE | `--loss ce_tersfrekans` (w_c = N/(K·n_c)) | Z1 (gradyan-düzeyi dengeleme) | **+2.0 … +5.0** (Gessert 2018 Tab.II +3.8) | > +8.0 | ≈ 0.65 | 1.1 GPU-saat; ~3 satır kod | 3.5 × 0.65 / 1.1 ≈ **2.1** |
| 3 | **H03** | A5/A10 — sınıf-dengeli örnekleme | `--sampler sinif_dengeli` (WeightedRandomSampler 1/n_c, num_samples=len(train)) | Z1 (veri-düzeyi dengeleme) | **+1.0 … +4.0** (Gessert 2018 Tab.II +3.2) | > +7.0 | ≈ 0.55 (NV temsil bedeli riski) | 1.1 GPU-saat; ~10 satır kod | 2.5 × 0.55 / 1.1 ≈ **1.25** |

**Tur 1 toplam tahmini bütçe:** 3 × ≈1.1 = **≈ 3.3 GPU-saat** (duman + ön-uçuş + 3 seed × 20 ep, T4 ≈ 18 dk/koşum).
En kötü durum (üç kart da UZAT bandına düşer): + 3 × 0.6 (varyant seed 3,4) + 0.6 (baseline seed 3,4, paylaşılan) = **≈ 5.7 GPU-saat**.
Tur payı (59/6 ≈ 9.8 GPU-saat) içinde; tur sonrası kalan ≈ 53–56 GPU-saat.

**Kullanıcı onayı gerektiren kart: YOK.** Üç kart da split, metrik, veri seti veya değerlendirme protokolünü değiştirmez;
eklenen "son-5 ortalaması" ve "LA-referansı" yalnız mevcut koşum çıktılarından (`gecmis.csv`, `val_pred.csv`, `train.csv`)
hesaplanan ikincil analiz satırlarıdır, test'e dokunmaz. (Tur-1 kart onayı kullanıcı tarafından önceden verildi — `konu.md`.)

## Neden bu sıra

1. **Neden A5 ve neden üç ayrı A5 kartı.** Hata analizinin en büyük kütlesi Z1 (azınlık→NV kaçışı, BAcc kaybının %52'si) ve
   bunun büyük kısmı ayrışabilirlik değil **karar sınırı/önsel** sorunu (DF AUC 0.961 / recall 0.471; post-hoc τ=1 log-önsel
   çıkarımı tek başına +5.4). Konu başlığı ("dengeli loss") ve katalog stratejisi #2 de bu aileyi gösteriyor. Üç kart, aynı
   hedef riski (dengeli hata; üçü de Fisher-tutarlı) **üç farklı müdahale noktasından** uygular: logit/marj (H01), gradyan
   ağırlığı (H02), veri dağılımı (H03). Bu, makalenin ana tablosunu ("hangi düzeyde dengeleme, bedava eşik kaymasının ötesine
   geçiyor mu?") tek turda, eşleştirilmiş seed'lerle kurar.
2. **H01 önce:** en yüksek beklenen kazanç ve **ayırt edici** kart. Menon 2021 Tab.3'e göre LA-kayıp ≈ post-hoc LA (+0.3…+2.1);
   bizim post-hoc teşhisimiz zaten +5.4. H01'in ΔLA sonucu (varyant − baseline+post-hoc LA) "eğitim-zamanı katkı var mı"
   sorusunu doğrudan yanıtlar. Risk: beklenen üst uç (+5.5) çıpa eşiğine (+6) yakın → İNCELE olasılığı ≈ %20; eşik
   gevşetilmedi, ön-kayıtlı İNCELE kontrol listesi kartta.
3. **H02 ikinci:** ISIC'te en iyi belgelenmiş tek dengesizlik müdahalesi (Gessert 2018, +3.8; Gessert 2020 k=1 en iyi), kodu en
   ucuz (tek satır). Menon/Byrd–Lipton "ayrışabilir rejimde ağırlığın sönmesi" öngörüsünü `gecmis.csv` üzerinden (epoch 6–10 vs
   son-5 Δ) sınar → başarısız olsa bile mekanizma bulgusu üretir. Katalogdaki "class-balanced loss" maddesini β→1 limitiyle karşılar
   (CB β=0.999 ablasyon olarak ertelendi).
4. **H03 üçüncü:** beklentide H02 ile aynı dengeli risk, ek olarak NV'nin az görülmesi (epoch başına ~%21) ve DF'nin ~12× tekrarı
   nedeniyle temsil/ezber riski → en düşük P(TUT). Yine de "kayıp-düzeyi vs veri-düzeyi" karşılaştırması (Gessert Tab.II'de
   −0.6) makale tablosu için gerekli ve maliyeti diğerleriyle aynı.

## Tur 1 ortak karar protokolü (üç kartta aynı; betikle denetlenebilir)

- Ana: `val_bacc` (en iyi val-BAcc epoch'u, rakiple aynı kural). İkincil (zorunlu): `val_bacc_son5_ort` (`gecmis.csv` epoch 16–20).
  Gerekçe: hata-analizi §6 — seçim iyimserliği +2.1 ± 0.5 puan, epoch-arası |ΔBAcc| 2.0 puan > seed std 0.69.
- **TUT** = Δb ≥ +1.0 puan **ve** Δ5 ≥ +1.0 puan (aynı yön) **ve** ≥ 2/3 seed'de eşleştirilmiş Δb > 0 **ve** eşik altı.
  **ÖLDÜR** = Δb ≤ +0.5 puan **veya** Δ5 ≤ 0. **İNCELE** = kart eşiği aşıldı veya mutlak > 0.84. **UZAT** = ara bant → seed 3,4
  (baseline'a da), n=5'te bir kez; TUT değilse ÖLDÜR. (+0.5 puan = konu durma kuralı eşiği; +1.0 = seed std'nin ~1.5×'i.)
- **LA-referansı (ikincil, yeni eğitim yok):** baseline + post-hoc LA τ=1, seed başına 0.739649 / 0.752417 / 0.756949
  (`sonuclar/hata-kirilim.csv` satır 219). TUT kararını değiştirmez; yalnız makaledeki iddia etiketini belirler:
  ΔLA ≥ +1.0 puan ve ≥ 2/3 seed pozitif → "eğitim-zamanı katkı"; değilse → "post-hoc eşik kaymasına eşdeğer/altında".
  Sınırlama: LA-ref, argmax-BAcc ile seçilmiş epoch'tan geliyor (LA-BAcc'a göre en iyi epoch değil; epoch-başı olasılıklar
  kaydedilmedi) → muhafazakâr referans; +1.0 marj bu yüzden konuldu. LA-ref'in son-5 karşılığı hesaplanamaz.
- **Çoklu karşılaştırma notu:** üç kart aynı baseline'a karşı n=3; p-değerleri düzeltmesiz raporlanır, karar Δ-eşikleri ve
  yön uyumuyla verilir (D2: "anlamlı" kelimesi yalnız p<0.05 + pratik marj ile).
- **Birleştirme yok:** üç A5 kartı aynı önseli düzelttiği için ikame (substitute) müdahalelerdir; ikisinin birleşimi önseli iki
  kez düzeltir (ör. LA-kayıp + ters-frekans ağırlık). Tur 1'den birden fazla TUT çıkarsa **birleşim kartı yazılmaz**; sonraki
  ebeveyn = en yüksek Δb'li TUT (eşitlikte Δ5, sonra ΔLA) — kararı tahlilci verir.
- **Post-hoc LA'nın kendisi** tur 1'de leaderboard varyantı değildir (teşhis). K5'te A8 "son itme" satırı olarak (τ=1 sabit,
  val'de ayar yok) tabloya girebilir; bu ayrı karar.

## Tur 1'e alınmayan adaylar ve neden

| Aday | Aile | Neden şimdi değil | Ne zaman |
|---|---|---|---|
| Focal loss | A5 | Çıpa −1…+1 (ECL Tab.1 −0.8; Gessert 2020 "iyileştirme yok"); en düşük beklenen kazanç. Katalogda adı geçtiği için ucuz bir "katalog uyumu / başarısız deneme" kartı olarak tutulur | Tur 2–3, bütçe artarsa |
| LDAM-DRW | A5 | İki bileşen (marj + gecikmeli ağırlık) → tek-değişken değil; H01 (marj) ve H02 (ağırlık) sonuçlarından sonra yalnız DRW kartı daha bilgilendirici | H02 sönüm gösterirse tur 2 (DRW tek başına) |
| CB loss β=0.999 (Cui 2019) | A5 | H02'nin yumuşatılmış hâli; ISIC 2018 BAcc ölçümü yok (kütüphane-varsayılan) | H02 ablasyonu |
| Çözünürlük 224→384 | A4 | Z2 (MEL/BKL AUC 0.912/0.942) için en doğrudan aile, ama ~×3 süre (≈ 2.7 GPU-saat/kart); önce Z1 kapatılmalı ki ebeveyn önsel-düzeltilmiş olsun | Tur 2 (ebeveyn = tur-1 kazananı) |
| Cosine lr + EMA / AdamW | A11 | Z3 gürültüsünü azaltır ama baseline rejimini değiştirdiği için tur-1'in LA-referans karşılaştırmasını bozar (LA-ref baseline rejiminde ölçüldü) | Tur 2–3 |
| Metadata füzyonu (yaş/lokasyon) | A6 | MEL recall 30–59 yaşta 0.44 (Z2) sinyali var; ama `--metadata` kancası henüz yok (kod maliyeti), resmî testte −0.2 (Gessert 2020) | Tur 3 |
| Renk artırma / Shades of Gray | A3/A7 | Çıpa 0…+2 / −1…+2, ISIC 2018 DL ablasyonu yok; Z5 kaynak kayması iç val'de küçük | Tur 3–4 |
| EffNet+ConvNeXt ensemble + TTA | A9/A8 | Son itme; makale katkısı değil (kütüphane sıralama ilkesi) | Son tur |

## Öldürülen / kapanmış kartlar
- Yok (tur 1; `hipotezler/` boştu). Kart id'leri H01–H03 kullanıldı; sonraki kart H04'ten başlar.

---

# Tur 2

*hipotez-tasarimcisi · tur 2 · 2026-12-02 · ebeveyn: `h01-la-kayip` (val_bacc 0.7570 ± 0.0178, n=3; runs
`20261202-115232_h01-la-kayip_s0`, `20261202-121201_h01-la-kayip_s1`, `20261202-123126_h01-la-kayip_s2`) · harcanan ≈ 8.8 / 60 GPU-saat ·
kalan ≈ 51 GPU-saat / 5 tur (tur payı ≈ 10.2) · durma sayacı 0/2*

## Tur 1 kartlarının durumu (kapanış; `sonuclar/tahlil-tur1.md`)
- **H01** — İNCELE → teşhis kapandı ("eşik üstü, mekanik açıklamalı"; kontrol listesi (i)–(v) temiz; Δb +6.09 > tavan +6.0, ΔLA +0.73).
  TUT etiketi **verilmedi**, tavan gevşetilmedi. **Tur-2 ebeveyni** (aşağıda sapma kaydı).
- **H02** — TUT (ödünleşim: makro AUC −0.64, MEL AUC −2.0, NV recall −12.2, Byrd–Lipton sönümü 3.3 puan). Ebeveyn seçilmedi.
- **H03** — TUT (zayıf; p = 0.197, seed std 3.9×). Ebeveyn seçilmedi.
- Öldürülen kart yok. Tur 1'in bilimsel sonucu: üç A5 müdahalesi de Z1'i kapattı, **hiçbiri AUC'yi artırmadı**, hiçbiri post-hoc LA'yı +1 puan geçmedi
  → "dengeli loss" ekseninde bu rejimde ek kazanç kalmadı; kalan kütle **temsil** (Z2) ve **gürültü** (Z3).

## Ebeveyn kuralından gerekçeli sapma (kayıt)
Tur-1 kuralı (lafzen): "sonraki ebeveyn = en yüksek Δb'li **TUT**" → H02. Uygulanan: **H01**. Gerekçe (`tahlil-tur1.md` §6a, şef kararı
`orkestrasyon_durumu.md` 2026-12-02 K4c/4d, kullanıcının önceden verdiği onay politikasıyla): (1) H01'in İNCELE'si mekanik olarak kapandı
(sızıntı/hata yok, aşım 0.09 puan); tur-1 kuralı İNCELE-kapalı kartı kapsamıyordu. (2) H01 her sıralama ölçütünde H02'nin üstünde
(Δb +6.09 vs +4.74; Δ5 +6.20 vs +2.92; ΔLA +0.73 vs −0.62; ΔAUC −0.10 vs −0.64). (3) H01 çıktısı post-hoc LA'ya eşdeğer → üstüne gelen her
Δ doğrudan "bedava eşik kaymasının ötesi" olarak okunur; H02 ebeveyni Z2'yi zaten kötüleştirmişti (MEL AUC −2.0) ve tur-2 kartlarının hedefi tam olarak Z2.
**Eşik gevşetilmiş sayılmaz:** H01'e TUT verilmez; "literatür üstü kazanç" diye sunulmaz.

## Tur 2 — açık kartlar (öncelik sırasıyla)

| Sıra | Kart | Aile | Tek değişiklik (ebeveyn H01'e göre) | Hedef hata | Beklenen Δb vs H01 (kaynak) | Beklenen ΔAUC makro / ΔMEL AUC | Görülmemiş eşiği | P(TUT) | Maliyet (UZAT tavanı) | Skor = E[Δ]×P / GPU-saat |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **H04** | A3 — RandAugment | `--aug randaug_m9` (timm `rand-m9-mstd0.5-inc1`, `force_color_jitter=True`; RRC/flip/CJ 0.2 aynı) | Z2 (MEL/BKL AUC), Z3/Z4 (geç-epoch aşırı uyum, seçim gürültüsü) | **+0.0 … +2.0** (çıpa §5 "0…+2"; kütüphane A3 0.3–1.5; ISIC sayısı DOĞRULANAMADI) | −0.2…+0.6 / −0.5…+1.5 | > +4.0 (ΔAUC > +2.0) | ≈ 0.35 | ≈ 1.3 (2.05) GPU-saat | 1.0 × 0.35 / 1.3 ≈ **0.27** |
| 2 | **H05** | A4 — çözünürlük | `--img 384 --onbellek onbellek_384` (girdi çözünürlüğü uçtan uca; önbellek kısa kenar 256→384 aynı betik) | Z2 (en doğrudan AUC ailesi; ince ölçekli dermoskopik yapılar) | **+1.0 … +3.0** (çıpa §5; Gessert 2020 Tab.1 +2.0 omurga-karışık) | +0.2…+0.8 / +0.5…+2.5 | > +5.0 (ΔAUC > +2.0) | ≈ 0.50 | ≈ 3.3 (5.2) GPU-saat | 2.0 × 0.50 / 3.3 ≈ **0.30** |
| 3 | **H06** *(koşullu)* | A7/A3 — renk sabitliği | `--aug standart_sog` (Shades of Gray p=6, train+eval başında, görüntü-başına) | Z5 (kaynak/edinim kayması: rosendahl 0.607, histo 0.644) | **−1.0 … +2.0** (çıpa §5 SoG; kütüphane-varsayılan; DL BAcc ablasyonu yok) | −0.3…+0.3 / −1.0…+1.0 | > +4.0 (ΔAUC > +2.0) | ≈ 0.15 | ≈ 1.2 (1.85) GPU-saat | 0.4 × 0.15 / 1.2 ≈ **0.05** |

**Tur 2 tahmini bütçe:**
- Ortak: ebeveyn referans kolu `ebeveyn-h01-onucus` (seed 0,1; 3 ep) ≈ **0.12**; `onbellek_384` üretimi (H05 bütçesinde).
- Kartlar (UZAT'sız): H04 1.3 + H05 3.3 + H06 1.2 → **≈ 5.9 GPU-saat** (ref kolu dahil).
- En kötü durum (üç kart da UZAT): + 0.75 (H04 s3,s4) + 1.9 (H05 s3,s4) + 0.65 (H06 s3,s4) + 0.65 (H01 s3,s4, paylaşılan) → **≈ 9.9 GPU-saat** ≤ tur payı 10.2.
- Tur sonrası kalan: ≈ 41–45 GPU-saat / 4 tur. VM kaybı riski: koşum-başı Drive senkronu (tur-1 YENİDEN-2'de kuruldu) korunur; `onbellek_384` senkronlanmaz (6 GB, ~10 dk'da yeniden üretilir).

**Kullanıcı onayı gerektiren kart: YOK.** Hiçbir kart split, metrik, veri seti veya değerlendirme protokolünü değiştirmez. Şef notu (onay değil, kayıt):
H05 farklı bir **önbellek** (aynı split hash'leri, aynı betik, kısa kenar 384) kullanır — `onbellek_olustur.py` başlığındaki "farklı önbellekle koşulmuş
kollar karşılaştırılmaz" kuralına bilinçli, tek-kartlık istisnadır çünkü önbellek çözünürlüğü manipüle edilen değişkenin kendisidir; önbelleğin tek
başına etkisi H05 ablasyon (a) kontrol koluyla ölçülmeden "çözünürlük etkisi" iddiası yazılmaz. H06'nın değerlendirme dönüşümüne eklediği SoG modelin
girdi hattının parçasıdır (görüntü-başına, istatistiksiz); metrik/split değişmez.

## Neden bu sıra

1. **Neden temsil aileleri (A3/A4/A7) ve neden A5 değil.** Tur 1 hata kütlesini değiştirdi: Z1 (→NV kaçışı) 15.8 → 6.4 puana indi; kalan kayıp
   MEL (recall 0.635, AUC 0.906) ve BKL (0.636 / 0.942) ayrışabilirliğinde ve 2 puanlık seçim gürültüsünde. AUC'yi hiçbir A5 kartı oynatmadı → bir
   sonraki kazanç **sıralama kalitesinden** gelmeli. Konu başlığının ikinci yarısı ("güçlü augmentation") ve katalog stratejisi #3 (renk, RandAugment)
   tam bu kütleyi hedefler. Tur-2 kartlarının hepsi önsel-bağımsız ölçütle (makro/MEL/BKL AUC, geri-ayar BAcc) "temsil kazancı mı, karar-sınırı mı"
   ayrımını kendi içinde yapar.
2. **H04 birinci (skor ≈ H05, ama konunun çekirdeği ve ucuz).** Skorlar tahmin belirsizliği içinde eşit (0.27 vs 0.30). H04 sıralamada öne alındı çünkü
   (a) makalenin başlıktaki ikinci manipülasyonudur — "dengeli loss × güçlü artırma" tablosunun hücresi; (b) 2.5× ucuz → erken bilgi ve VM kaybına karşı
   düşük maruziyet; (c) ön koşulu yok (H05'in önbellek üretimi ve bellek riski var). Risk: dermoskopide renk ipucunu bozan işlemler (Invert/Solarize)
   ve 20 epoch sabit-lr'de eksik uyum → Δb ≤ 0 olasılığı ≈ %30; bu yüzden P(TUT) düşük tutuldu.
3. **H05 ikinci (en yüksek beklenen kazanç, en pahalı).** Z2 için literatürde en doğrudan aile (Gessert 2020'de çözünürlük+omurga +2…+3); beklenen
   AUC artışı en büyük. Maliyet ×2.5–3.2 ve b32'de OOM riski ön-uçuş/duman kapısında yakalanır (OOM → teknik ÖLDÜR, batch küçültülmez).
4. **H06 üçüncü ve koşullu.** Beklenti zayıf (çıpa −1…+2, DL BAcc ablasyonu yok) ve asıl kazancın dış-kaynak test görüntülerinde olması beklenir (iç
   val'de ölçülemez). Yine de konu stratejisi "renk" maddesini tek değişkenle karşılar ve alt-grup (rosendahl/histo) bulgusu üretir; bütçe kapısıyla koşar.
5. **Önsel-bağımsız ölçüt zorunlu.** Ebeveyn H01 önseli zaten düzelttiği için tur-2'de Δb kazancının "temsil" mi yoksa "epoch seçimi şansı" mı olduğu
   AUC ve geri-ayar BAcc ile ayrılır; her kartta AUC çöküşü bir ÖLDÜR koşuludur (BAcc artsa bile).

## Tur 2 ortak karar protokolü (üç kartta aynı; betikle denetlenebilir — `scripts/tur2_ikincil.py` önerisi, `--ebeveyn h01-la-kayip`)

- Δ'lar **H01'e göre**, aynı seed'lerle eşleştirilmiş (s0/s1/s2 → H01 0.7524 / 0.7420 / 0.7766). Ana `val_bacc` (en iyi epoch); ikincil zorunlu
  `son5` (ep 16–20). k = #{s: Δb_s > 0}.
- **TUT** = Δb ≥ +1.0 **ve** Δ5 ≥ +1.0 **ve** k ≥ 2 **ve** İNCELE değil **ve** AUC çöküşü yok (tur 1 ile aynı eşikler).
- **ÖLDÜR** = Δb ≤ +0.5 **veya** Δ5 ≤ 0 **veya** AUC çöküşü **veya** ön-uçuş süre kapısı (H04/H06: > 2.0× `ebeveyn-h01-onucus`; H05: > 4.0×) **veya** (H05) OOM.
- **AUC çöküşü** = (ΔAUC_makro ≤ −1.0 puan **ve** ≥ 2/3 seed negatif) **veya** ΔAUC_MEL ≤ −2.5 puan. Gerekçe: tur-2 kartlarının mekanizması temsil
  iyileştirmesidir; ebeveyn makro AUC std 0.65 puan → n=3 eşleştirilmiş fark SE ≈ 0.5 → −1.0 ≈ 2 SE; MEL AUC baseline std 0.8 puan → −2.5 ≈ 3 SE.
- **İNCELE** = Δb veya Δ5 > kart tavanı (H04 +4.0, H05 +5.0, H06 +4.0) **veya** ΔAUC_makro > +2.0 puan **veya** mutlak val_bacc > 0.84.
- **UZAT** = ara bant → varyanta **ve H01'e** seed 3,4; kural n=5'te bir kez; TUT değilse ÖLDÜR.
- **İddia etiketi (karar değil):** "temsil kazancı" yalnız ΔAUC_makro > 0 (≥ 2/3 seed) **ve** Δ geri-ayar BAcc (`argmax(log p + log π)`; H01 0.6542) ≥ +1.0;
  aksi halde "karar-sınırı/seçim kazancı". "Eğitim-zamanı katkı / post-hoc LA'nın ötesi" artık **doğrudan Δb** ile okunur (H01 ≈ post-hoc LA);
  bilgi satırı ΔLA_ref = varyant − (baseline + post-hoc LA τ=1; 0.739649 / 0.752417 / 0.756949).
- **Ön-uçuş:** yalnız sağlık kapısı (sonlu, seed farkı, `yon_vs` toleranslı, `tavan`, `sure_orani`); **ΔLA kapısı yok** (3 ep / n=2'de karar gücü yok;
  tahlil-tur1 §6b). Tur-2 kuyruğuna **ebeveyn referans kolu `ebeveyn-h01-onucus`** (H01 komutu, `--asama 2`, seed 0,1) eklenir — tur 1'de kuyruk-içi
  referans olmadığı için `tavan`/`sure_orani` kapıları "veri yok" uyarısıyla geçmişti. Ad, tur-1 `h01-la-kayip-onucus` koşumlarıyla havuzlanmasın diye farklıdır.
  Aşama-3 `tavan`/`sure_orani` referansı (`h01-la-kayip`, tur-1 kuyruğunda) kapıda görünmezse `tur2_ikincil.py` mekanik kuralı denetler.
- **Birleştirme yok:** H04/H05/H06 tur 2'de birleştirilmez. Birden fazla TUT çıkarsa tur 3'te **açık "birleşim" kartı** yalnız her biri tek başına TUT
  almışsa yazılabilir; sonraki ebeveyn = en yüksek Δb'li TUT (eşitlikte ΔAUC_makro, sonra Δ5).
- **Durma kuralı:** tur-2 Δ = en iyi TUT kartın Δb'si (H01'e göre). TUT yoksa veya en iyi Δb < +0.5 → sayaç 1/2.

## Önerilen yürütme sırası (kuyruk; şef/deney-yurutucu)
1. `onbellek_384` üretimi (CPU, kuyruktan önce; `split_sha256` eşleşmesi günlüğe).
2. `ebeveyn-h01-onucus` s0,s1 → dumanlar (H04, H05 [GPU'da], H06) → ön-uçuşlar (H04, H05, H06).
3. Tam: **H04** s0–s2 → **H05** s0–s2 (kuyruk `tur2a`).
4. H04/H05 mekanik kuralı → UZAT gerekiyorsa **H01 s3,s4** + ilgili varyant s3,s4 (kuyruk `tur2b`; UZAT, H06'dan önceliklidir).
5. **H06 bütçe kapısı:** H06 tam aşaması yalnız tur-2 kümülatif harcaması ≤ **8.5 GPU-saat** ise başlar (beklenen ≈ 4.9; en kötü UZAT'larla ≈ 8.3);
   aşılırsa H06 tur 3'e ertelenir — o sırada ebeveyn H01'den farklıysa H06 koşulmaz, **H06b** açılır.

## Tur 2'ye alınmayan adaylar ve neden

| Aday | Aile | Neden şimdi değil | Ne zaman |
|---|---|---|---|
| DRW (gecikmeli yeniden ağırlıklandırma) | A5 | H02 sönümü gözlendi ama DRW de bir önsel düzeltmesidir → H01 ebeveyni üstünde önseli iki kez düzeltir; post-hoc LA tavanına takılır (tahlil-tur1 §6c) | Yalnız ablasyon / başarısız-deneme satırı |
| Focal loss | A5 | Çıpa −1…+1; kalan hata kütlesi A5'te değil | Katalog uyumu için K5'e kadar bütçe artarsa |
| A5 birleşimleri (LA + ağırlık/örnekleme, LA + post-hoc LA) | A5 | "Birleştirme yok" kuralı; H01 + post-hoc LA zaten −1.7 verdi | — |
| Cosine lr + EMA | A11 | İki değişken (çizelge + EMA) → tek kart olamaz; ayrıca cosine son epoch'larda lr'yi düşürdüğü için Δ5'i mekanik olarak şişirir → TUT kuralının Δ5 ayağı bu kartta ayrı tanım ister | Tur 3: önce tek-değişken "cosine lr" kartı (Δ5 yerine son-epoch kuralıyla), EMA ayrı |
| Metadata füzyonu (yaş/lokasyon) | A6 | `--metadata` kancası yok (kod maliyeti); resmî testte −0.2 (Gessert 2020); MEL 30–59 yaş sinyali hâlâ geçerli | Tur 3 |
| RandAugment'ın düz-CE baseline üstünde koşumu | A3 | H04 ablasyon (c) — etkileşim satırı; H04 TUT almadan anlamsız | H04 TUT olursa |
| τ ∈ {0.5, 1.5} (H01 doz-yanıtı) | A5 | Ebeveyn ablasyonu; tur-2 kazancı ölçülmeden önceliksiz | K5 |
| EffNet+ConvNeXt ensemble + TTA | A9/A8 | Son itme; makale katkısı değil | Son tur |

## Öldürülen / kapanmış kartlar (tur 2 başı)
- Öldürülen: yok. Kapanan: H01 (İNCELE-kapandı → ebeveyn), H02 (TUT, ebeveyn değil), H03 (TUT-zayıf, ebeveyn değil).
- Kart id'leri H04–H06 kullanıldı; sonraki kart H07'den başlar (düzeltmeler H04b/H05b/H06b).

---

# Tur 3

*hipotez-tasarimcisi · tur 3 · 2026-12-03 · ebeveyn: `h05-cozunurluk-384` (val_bacc 0.7717 ± 0.0050, n=3; runs
`20261202-174254_h05-cozunurluk-384_s0`, `20261202-183059_h05-cozunurluk-384_s1`, `20261202-191806_h05-cozunurluk-384_s2`; s0/s1/s2 = 0.7682 / 0.7694 / 0.7774,
son-5 0.7464 / 0.7459 / 0.7556) · harcanan ≈ 15.4 / 60 GPU-saat · kalan ≈ 44.6 GPU-saat / 4 tur (tur payı ≈ 11.2; görev tavanı ≈ 11) · durma sayacı 0/2*

## Tur 2 kartlarının durumu (kapanış; `sonuclar/tahlil-tur2.md`)
- **H05** — TUT (notlu): Δb +1.47 (k 3/3, p = 0.20 vs H01), Δ5 +1.23, ΔMEL AUC +1.98, ΔBKL AUC +1.86, Δ geri-ayar +5.27, ΔLA_ref +2.20; bedel 2.44× süre,
  DF recall −9.8, ECE +1.4. **"Çözünürlük" iddiası ablasyon (a)'ya bağlı.** Tur-3 ebeveyni (tur-2 kuralıyla sapmasız: tek TUT).
- **H04** — ÖLDÜR (Δ5 −0.28 ≤ 0; MEL AUC 3/3 düşüş, eksik uyum). **H06** — ÖLDÜR (Δb −0.44, Δ5 −1.47; MEL AUC 3/3 düşüş; rosendahl iyileşmedi).
- H06'nın koşullu maddesi gereği H06 tur 3'te koşulmaz; **H06b açılmadı** (yeni gerekçe yok; renk alanına dokunan iki bağımsız müdahale MEL AUC'yi düşürdü).
- Tur 2'nin bilimsel sonucu: kalan kazanç girdi **ayrıntısından** geldi (H05); renk alanı artırma/normalizasyonu bu rejimde katkısız.

## Tur 3 — iş kalemleri (öncelik sırasıyla)

| Sıra | Kalem | Tür | Tek değişiklik | Hedef | Beklenen (kaynak) | Görülmemiş eşiği | P(TUT) | Maliyet GPU-saat (UZAT tavanı) | Skor = E[Δb]×P / GPU-saat |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `onbellek_384` (VM yeniyse) | ön koşul | — | — | `split_sha256` = 256'lık önbellek | — | — | 0.15 | — |
| 1 | **A(a)** `h05-abl-a-onbellek384-img224` | **H05 ablasyonu — kart DEĞİL, karar yok** | H01 aynen + `--onbellek onbellek_384` (`--img 224`) | H05 iddiasının ayrıştırılması (çözünürlük vs kaynak ayrıntısı) | Δ_kaynak (K − H01) **−0.5 … +1.0**, Δ_çöz (H05 − K) **+0.5 … +2.0** (yerel mekanizma; literatürde ayrışma ölçümü yok) | — | — | 1.3 (+0.75 koşullu s3,s4) | zorunlu |
| 2 | **H07** | A11 — lr çizelgesi | `--zamanlayici cosine` (t_initial 20, ısınma 0, lr_min 1e-6) | Z3/Z4: seçim gürültüsü (en iyi − son-5 2.24), geç-epoch salınımı | Δb **−0.5 … +1.5**; Δ5 +1.0…+3.0 (mekanik); Δ5b −1.0…+1.0 (Bag of Tricks Tab. 6 +0.75; kütüphane A11 0.2–1.0) | Δb > +2.0 / Δ5 > +4.5 / Δ5b > +2.0 / ΔAUC > +2.0 | ≈ 0.30 | 2.7 (4.3) | 0.5 × 0.30 / 2.7 ≈ **0.056** |
| 3 | **H08** | A3 — yalnız-geometrik RandAugment | `--aug geo_randaug_m9` (Rotate/ShearX/ShearY/TranslateX/YRel; m9, n2; CJ 0.2 korunur) | Z2 (MEL/BKL ayrışabilirliği) + Z3 (aşırı uyum); renk ipucuna dokunmadan | Δb **−0.5 … +1.5**; Δ5 −0.5…+1.5; ΔMEL AUC −0.5…+1.0 (çıpa §5 0…+2; kütüphane A3; Pérez 2018 yön; yerel H04) | Δb/Δ5 > +4.0 / ΔAUC > +2.0 | ≈ 0.25 | 2.9 (4.6) | 0.5 × 0.25 / 2.9 ≈ **0.043** |
| 4 | **Güç uzatması** H05 s3,s4 + H01 s3,s4 | UZAT (planlı; karar değil) | aynı komutlar, yeni seed'ler | H05 vs H01 p = 0.20 → n=5; H07/H08 UZAT'ının ebeveyn seed'leri | — | — | — | 2.2 (1.57 + 0.64) | zorunlu (K5 "mümkünse 5 seed") |
| — | `ebeveyn-h05-onucus` s0,s1 | ön-uçuş referans kolu | H05 komutu `--asama 2` | aşama-2 kapıları (H07/H08/A(a) `sure_orani`, `yon_vs`, `tavan`) | — | — | — | 0.3 | — |

**Kullanıcı onayı gerektiren kart: YOK.** H07 epoch sayısını (20), seçim kuralını ve değerlendirmeyi değiştirmez (yalnız eğitim içi lr eğrisi); H08 yalnız
train artırması; A(a) ve güç uzatması mevcut komutların aynısı (aynı split hash'leri). Kayıt notu (M3): rakip çizelgesiz koşuldu (Karabiyik Tab. 4 protokolü);
H07 TUT alırsa "cosine rakibe de verildiğinde" adalet satırı K5'te zorunludur (H07 ablasyon (a)). A(a) kolu `onbellek_olustur.py` "farklı önbellekle koşulmuş kollar
karşılaştırılmaz" kuralına H05 ile **aynı belgelenmiş istisnadır** — önbellek tam olarak ölçülen değişkendir.

**Neden H09 yok:** UZAT'sız taban 9.6 GPU-saat; H05 soyunda üçüncü bir kart (+2.7–2.9) turu ≈ 12.4'e çıkarır (görev tavanı ≈ 11). Bekleyen tek güçlü aday
(metadata füzyonu, A6) `--metadata` kancası olmadığı için kod maliyeti taşıyor ve ebeveyni tur-3 sonucuna (H05 / H07 / A(a)-E2) bağlı → tur 4'te ön-kayıt edilmesi
daha doğru (ebeveyni şimdi sabitlemek, tur-3 sonucunu görmeden yanlış ebeveyne kart yazmak olur).

## A(a) — H05 ablasyon (a) önbellek-kontrol kolu: ön-kayıtlı okuma ve kayıt kuralı

*H05 kartının üst tablosu değiştirilmez (M1); ablasyonun tanımı H05 "Ablasyon planı (a)"dadır. Aşağıdaki okuma kuralı koşumdan ÖNCE burada kayda geçer.*
- **Kol:** `h05-abl-a-onbellek384-img224` = `h01-la-kayip` komutu aynen (`--loss la_tau1`, `--img 224`, b32, Adam 1e-4 sabit, 20 ep, RRC/flip/CJ 0.2) **+
  `--onbellek <...>/onbellek_384`**; seed 0,1,2 (H01 ve H05 ile eşleştirilmiş). Uygulama: `varyantlar/h05-abl-a-onbellek384-img224/kos.py` — H01 modülünü
  yükler, H05 modülünün `onbellek_denetle`'sini (kısa kenar 384, [512, 384], `tamam`) kullanır, `--img 224` **zorunlu** (384 verilirse SystemExit: kol H05'e
  dönüşür), `aug=standart`, `sampler=yok`; `bellek_meta.json` yazar. Yeni kanca yok; `rakip_kos.py` değişmez.
- **Tanımlar** (n=3, s∈{0,1,2}): Δ_kaynak = ort_s(K_s − H01_s); Δ_çöz = ort_s(H05_s − K_s); k_çöz = #{s: H05_s > K_s}. n=3'te Δ_kaynak + Δ_çöz ≡ +1.47
  (H05 − H01). Aynı ayrıştırma makro/MEL/BKL AUC ve geri-ayar BAcc için de raporlanır. Hesap: `tur2_ikincil.py --referans h01-la-kayip --varyant
  h05-abl-a-onbellek384-img224` ve `--referans h05-abl-a-onbellek384-img224 --varyant h05-cozunurluk-384` (yalnız runs/ okur).
- **Beklenti (ön-kayıt):** Δ_kaynak **−0.5 … +1.0** (merkez +0.3), Δ_çöz **+0.5 … +2.0** (merkez +1.2). Gerekçe: 224 değerlendirmesi tüm görüntüyü
  squash eder — 341×256 ya da 512×384 kaynaktan 224'e küçültülen girdiler neredeyse aynıdır; fark yalnız eğitimde küçük RRC kırpmalarının (scale 0.08)
  daha az büyütülmesinden gelir (dolaylı artırma-kalitesi etkisi). Literatürde bu ayrışmanın ölçümü yok (kaynak: yerel mekanizma, `tahlil-tur2.md` §2c).
- **Etiket kuralı (makale iddiası; karar değil):**
  - **E1 "çözünürlük etkisi":** Δ_çöz ≥ +1.0 **ve** k_çöz ≥ 2/3 → makalede "384 px girdi çözünürlüğü +Δ_çöz; kaynak ayrıntısı +Δ_kaynak".
  - **E2 "kaynak-ayrıntısı etkisi":** Δ_çöz ≤ +0.5 **ve** Δ_kaynak ≥ +1.0 → etiket "yüksek-ayrıntılı kaynak önbellek / kırpma kaynağı" (çözünürlük değil);
    tur-4 notu: K (224 px, ≈ H01 maliyeti) **ucuz ebeveyn adayı** — ebeveyn değişikliği tahlilci/şef kararıdır, ayrı gerekçeyle; tur-3 kart kararları
    H05'e göre ölçüldüğü için değişmez.
  - **E3 "ayrıştırılamadı":** diğer tüm durumlar → "384 girdi + 384 önbellek birleşik etkisi" etiketi korunur; K s3,s4 koşullu (bütçe kapısı aşağıda) ve
    H05/H01 s3,s4 ile n=5'te etiket kuralı bir kez yeniden uygulanır.
  - K > H05 (Δ_çöz < 0, k_çöz ≤ 1/3) → "384 girdi bu önbellekte zarar vermiyor/katkısız" notu; tahlilci tur-4 ebeveynini yeniden değerlendirir.
- **Sağlık (geçersizlik, karar değil):** `rakip_config.json` `img` 224 ve `onbellek_meta.kisa_kenar` 384 / `boyut_wh` [512, 384]; split sha256 H01 ile aynı; tam
  eğitim süre oranı vs H01 **0.9–1.6×** ve vs H05 **< 0.8×** (H05 hızında koşuyorsa 384 sızmıştır → geçersiz, `-v2`); val_bacc ∈ [0.62, 0.84].
- **Kuyruk beklentisi:** duman (GPU, 1 seed, 2 ep, 700/350): `sonlu`, `aralik` [0, 1], log'da `onbellek kisa_kenar=384`, RRC `size=(224, 224)`, değerlendirme
  `Resize(size=(224, 224))`. Ön-uçuş (s0,s1, 3 ep): `sonlu`, `farkli_seedler_farkli`, `aralik` [0.30, 0.84], `sure_orani` ref `ebeveyn-h05-onucus` `en_cok`
  **0.8** (plasebo kapısı: beklenen ≈ 0.45). Tam (s0–s2): `sonlu`, `farkli_seedler_farkli`, `min_kosum` 3, `aralik` [0.62, 0.84], `tam_protokol` [1, 1],
  `egitim_sure_sn` [60, 2700]. `tavan`/`yon_vs` kapısı yok (ablasyonun yönü ön-kayıtlı değil, beklenti aralığı yukarıda).
- **Kayıt:** (1) leaderboard'da `h05-abl-a-onbellek384-img224` satırı **"ablasyon"** etiketli; ebeveyn adayı değildir, durma kuralına sayılmaz; (2) sonuç ve
  etiket (E1/E2/E3) `sonuclar/tahlil-tur3.md`'de ayrı bölüm; (3) `hipotezler/H05.md` **Sonuç** bölümüne "Ablasyon (a) eki (tur 3)" alt maddesi eklenir
  (Sonuç koşum-sonrası alanıdır; üst tablo ve ön-kayıt metni değişmez); (4) `gunluk/deney-gunlugu.md` tur tablosuna "3 | H05-abl(a) | h01-la-kayip →
  h05-abl-a-onbellek384-img224 | runs | ort±std | Δ_kaynak / Δ_çöz | ABLASYON (karar yok) — E1/E2/E3" satırı.

## Güç uzatması (H05 s3,s4 + H01 s3,s4) — ön-kayıtlı okuma

- Koşumlar varyant adlarını korur (`h05-cozunurluk-384` s3,s4; `h01-la-kayip` s3,s4 — H01 `onbellek_256`, 224 px) → leaderboard n=5 havuzlar. Komutlar tur 1/2'de
  duman + ön-uçuştan geçtiği için doğrudan aşama 3 (beklenti: `sonlu`, `farkli_seedler_farkli`, `aralik` [0.62, 0.84], `tam_protokol` [1, 1]).
- **Tur-2 kararı değişmez (M9):** H05'in TUT'u n=3 ön-kayıtlı kuralla verildi. n=5 yalnız **iddia gücü etiketi** üretir (makale ve K5 için):
  Δb₅ (H05 − H01) ≥ +1.0 **ve** k ≥ 4/5 → "n=5'te tutarlı"; +0.5 < Δb₅ < +1.0 → "küçük etki"; Δb₅ ≤ +0.5 → "n=5'te doğrulanmadı" (makalede H05 kazancı bu
  etiketle yazılır; tahlilci tur-4 ebeveynini yeniden değerlendirir — H07/H08 kararları H05'e göre ölçüldüğü için etkilenmez). p eşleştirilmiş, düzeltmesiz.
- Aynı seed'ler H07/H08 UZAT'ının ve A(a) koşullu s3,s4'ün eşleştirme ebeveynidir (ek ebeveyn maliyeti yok).

## Tur 3 bütçesi

| Kalem | GPU-saat |
|---|---:|
| `onbellek_384` yeniden üretimi (VM yeniyse; CPU ama oturum süresi) | 0.15 |
| `ebeveyn-h05-onucus` s0,s1 (3 ep) | 0.30 |
| A(a) kontrol kolu: duman 0.03 + ön-uçuş 0.12 + tam 3 × ~0.37 (H01 × ~1.15, büyük kaynak çözme) | 1.30 |
| H07 cosine (duman + ön-uçuş + 3 × 0.78) | 2.70 |
| H08 geometrik RA (duman + ön-uçuş + 3 × 0.78–0.90) | 2.90 |
| Güç uzatması: H05 s3,s4 (1.57) + H01 s3,s4 (0.64) | 2.20 |
| **Toplam (UZAT'sız)** | **≈ 9.6** |
| Koşullu: ilk varyant UZAT'ı (H07 s3,s4 +1.57 **veya** H08 s3,s4 +1.7) | → ≤ 11.3 |
| Koşullu: A(a) s3,s4 (+0.75) — yalnız E3 **ve** UZAT kullanılmadıysa (kümülatif ≤ 10.5) | → ≤ 10.4 |

- **Sert tavan 11.3 GPU-saat.** İki kart birden UZAT'a düşerse **Δb'si büyük olan** (eşitlikte ucuz olan H07) tur 3'te uzatılır; diğerinin s3,s4'ü tur 4'ün
  ilk işi olur (kural n=5'te bir kez — değişmez; ebeveyn seed'leri zaten mevcut).
- Tur sonrası kalan ≈ 33–35 GPU-saat / 3 tur; K5 için ≥ 8 ayrılır (test yeniden-eğitimleri, H05 ablasyon (b) 320 px, (c) çapraz değerlendirme, H07 (a) adalet satırı).
- VM kaybı: koşum-başı Drive senkronu korunur; `onbellek_384` senkronlanmaz (6 GB; ~10 dk'da yeniden üretilir, `split_sha256` her seferinde günlüğe).
- Durma kuralı riski: P(tur 3'te hiç TUT yok) ≈ (1 − 0.30)(1 − 0.25) ≈ **0.53** → sayaç 1/2'ye çıkma olasılığı yüksek; bu, kalan hata kütlesinin seed
  gürültüsü bandına (eşleştirilmiş Δ std ≈ 1.3 puan) yaklaştığının ön-kayıtlı kabulüdür, kart beklentileri buna göre düşük tutuldu.

## Neden bu sıra

1. **A(a) birinci (kart değil, ama turun başı).** H05'in tek TUT'u şu an "384 girdi + 384 önbellek" birleşiğine ait; tez cümlesi ("çözünürlük") bu kol olmadan
   yazılamaz (H05 kartı ön-kayıtlı şart, tahlil-tur2 §2c). Ucuz (1.3), ön koşulu yok, H07/H08 yorumundan bağımsız; ayrıca E2 çıkarsa tur 4'ün ekonomisini
   değiştirir (224 px ebeveyn ≈ 2.2× ucuz) → bilgi değeri en erken burada. VM kaybına karşı da en kritik bilgi önce alınır.
2. **H07 ikinci (skor en yüksek).** P(TUT) en yüksek, CPU yükü sıfır (süre = ebeveyn), hedef Z3 her sonraki karşılaştırmanın gücünü düşüren gürültü:
   TUT alırsa sonraki turların eşleştirilmiş Δ std'si düşer. Tahlil önceliği 1. SIRALAMA Tur 2'nin "Δ5 mekanik şişer" itirazı **Δ5b ≥ 0** ayağıyla
   (≡ Δ5 ≥ +2.24) ön-kayıtta çözüldü — tur-2 kuralından daha sıkı, gevşek değil.
3. **H08 üçüncü.** Konu başlığının "güçlü augmentation" ayağının renk-dışı sınaması (H04'ün öldürülme nedeninin ayrıştırılması); başarısız olsa bile makale
   cümlesi üretir ("renk ipucu hipotezi": ΔMEL AUC işareti H04 ile yan yana). Skoru H07'den düşük: eksik-uyum riski (20 ep sabit lr) ve ±%40 öteleme/kayma
   kenar-kırpma riski; ayrıca CPU payı belirsiz.
4. **Güç uzatması dördüncü.** Karar değiştirmez; ama H07/H08 UZAT'ının ebeveyn seed'leri ve K5 "mümkünse 5 seed" hedefi için gerekli. Kartların tam
   koşumlarından sonra, varyant UZAT'larından önce koşar (VM kaybında öncelik korunur).
5. **Önsel-bağımsız ölçüt ve AUC çöküşü kuralı korunur** (tur 2 ile aynı eşikler): ebeveyn H05'in kazancı temsilden geldiği için tur-3 kartlarının bunu
   bozmaması ayrıca şarttır.

## Tur 3 ortak karar protokolü (betikle denetlenebilir — `scripts/tur2_ikincil.py --referans h05-cozunurluk-384 --onucus-ref ebeveyn-h05-onucus`)

- Δ'lar **H05'e göre**, aynı seed'lerle eşleştirilmiş (s0/s1/s2 → 0.7682 / 0.7694 / 0.7774; son-5 0.7464 / 0.7459 / 0.7556). UZAT'ta s3,s4 (güç uzatması koşumları).
- **TUT** = Δb ≥ +1.0 **ve** Δ5 ≥ +1.0 (**H07'de yerine Δ5b ≥ 0**) **ve** k ≥ 2 **ve** İNCELE değil **ve** AUC çöküşü yok.
- **ÖLDÜR** = Δb ≤ +0.5 **veya** Δ5 ≤ 0 **veya** AUC çöküşü **veya** ön-uçuş süre kapısı (H07/H08: `epoch_sure_ort_sn` > 1.5× `ebeveyn-h05-onucus`).
- **AUC çöküşü** (tur 2 ile aynı) = (ΔAUC_makro ≤ −1.0 puan **ve** k_AUC− ≥ 2) **veya** ΔAUC_MEL ≤ −2.5 puan — BAcc artsa bile ÖLDÜR. Not: H05 makro AUC
  seed std ≈ 0.33 puan (0.9653 / 0.9609 / 0.9673) → −1.0 bu ebeveynde ≈ 3 SE (tur 2'den muhafazakâr); eşik karşılaştırılabilirlik için değiştirilmedi.
- **İNCELE** = kart tavanları (H07: Δb > +2.0, Δ5 > +4.5, Δ5b > +2.0; H08: Δb/Δ5 > +4.0) **veya** ΔAUC_makro > +2.0 **veya** mutlak val_bacc > 0.84.
- **UZAT** = ara bant → varyanta s3,s4 (ebeveyn H05 s3,s4 güç uzatmasından); n=5'te bir kez; TUT değilse ÖLDÜR. Bütçe kapısı yukarıda.
- **İddia etiketleri (karar değil):** "temsil kazancı" (ΔAUC_makro > 0, ≥ 2/3 seed, **ve** Δ geri-ayar ≥ +1.0; H05 geri-ayar 0.7070); H07 için ayrıca
  "kararlılık bulgusu" (en iyi − son-5 ≥ 1.0 puan azaldı ve son-5 seed std ≤ ebeveyn); ΔLA_ref bilgi satırı.
- **Zorunlu ikincil (tahlil-tur2 §7d):** DF recall ve DF→NV oranı (H05 0.667 / 13.7 %; DF n=17 → 1 görüntü = 5.9 puan) her kartta raporlanır; ÖLDÜR koşulu değil.
- **Ön-uçuş yalnız sağlık kapısıdır**; kart sıralaması, budama veya "erken TUT" için kullanılmaz (tahlil-tur2 §5: tur-2'de sıralama tersindi). H07'nin ön-uçuşu
  çizelgeyi 3 epoch'a sıkıştırdığından mekanik olarak şişer (kartta not).
- **Süre oranı tek tanım:** tam eğitim `egitim_sure_sn` oranı (ebeveyn H05 2 824 s); ön-uçuş epoch oranı yalnız kapı içindir.
- **Birleştirme:** H07 ve H08 tur 3'te birleştirilmez. İkisi de TUT alırsa tur 4'te açık **birleşim** kartı yazılabilir (cosine eksik-uyumu gidererek geometrik RA'yı
  güçlendirebilir — etkileşim). Sonraki ebeveyn = en yüksek Δb'li TUT (eşitlikte ΔAUC_makro, sonra Δ5b/Δ5). TUT yoksa ebeveyn H05 kalır (A(a)-E2 ve güç
  etiketi tahlilcinin tur-4 ebeveyn değerlendirmesine girdi olur).
- **Durma kuralı:** tur-3 Δ = en iyi TUT kartın Δb'si (H05'e göre). TUT yoksa veya en iyi Δb < +0.5 → sayaç 1/2. A(a) ve güç uzatması sayılmaz.

## Önerilen yürütme sırası (kuyruk; şef/deney-yurutucu)
1. `onbellek_384` mevcut değilse üret (`onbellek_olustur.py --kisa-kenar 384`, değiştirilmeden); `split_sha256` 256'lık önbellekle eşleşmesi günlüğe.
2. Kuyruk **`tur3a`** (`kos --kademeli`, beklenti dosyası kuyruktan önce): dumanlar (A(a), H07, H08) → ön-uçuşlar (`ebeveyn-h05-onucus` s0,s1; A(a) s0,s1;
   H07 s0,s1; H08 s0,s1) → tam: **A(a)** s0–s2 → **H07** s0–s2 → **H08** s0–s2.
3. Kuyruk **`tur3b`** (güç uzatması, aşama 3): H05 s3,s4 → H01 s3,s4.
4. `tur2_ikincil.py` mekanik kuralı (H07, H08 vs H05; A(a) ayrıştırması) → kuyruk **`tur3c`**: UZAT (öncelik: Δb büyük olan; bütçe kapısı) → A(a) s3,s4 (yalnız E3 ve
   kümülatif ≤ 10.5).
5. Her kuyruk sonunda runs paketi + Drive senkronu; `test_` Grep denetimi (şef).

## Tur 3'e alınmayan adaylar ve neden

| Aday | Aile | Neden şimdi değil | Ne zaman |
|---|---|---|---|
| Metadata füzyonu (yaş/cinsiyet/lokasyon) | A6 | MEL hâlâ en büyük kayıp kalemi (MEL→NV 15.3 %) — en güçlü bekleyen aday; ama `--metadata` kancası yok (yalnız "yok"), çıpa 0…+2 (iç val), resmî ISIC 2019 testinde −0.2; tur-3 bütçesi doldu ve ebeveyn tur-3 sonucuna bağlı | Tur 4 (ebeveyn belli olunca ön-kayıt) |
| EMA (ağırlık ortalaması) | A11 | Ayrı tek-değişken kart; H07 sonucu önce gelmeli (cosine TUT ise EMA ebeveyni H07; değilse sabit-lr'de EMA farklı bir soru) | Tur 4 |
| Etiket yumuşatma | A5 | H05'in ECE +1.4 / aşırı güven ödünleşimini hedefler ama BAcc beklentisi küçük (Bag of Tricks Tab. 6 +0.40, ImageNet) ve LA-kayıpla etkileşim belirsiz | K5'e kadar bütçe kalırsa |
| Renk alanı varyantları (fotometrik RA, SoG doz-yanıtı, H06b) | A3/A7 | İki bağımsız kanıt: H04 ve H06'da MEL AUC 3/3 düştü | Dışarıda (yalnız başarısız-deneme satırları) |
| A5 kayıp varyantları (focal, DRW, CB-β) | A5 | Tur 1: önsel zaten düzeltildi; ebeveyn LA üstünde önseli ikinci kez düzeltir | Dışarıda |
| H05 ablasyon (b) 320 px doz-yanıt | A4 | Eğri raporu, val'de seçilmez; ~2.0 GPU-saat | K5 |
| H05 ablasyon (c) çapraz değerlendirme (eğitimsiz) | A4/A8 | Ağırlıklar Drive'daysa ~0.1 GPU-saat; opsiyonel, karar yok | Tur 3 içinde opsiyonel (ağırlık varsa), yoksa K5 |
| Omurga değişimi (ConvNeXt-T) | A4 | 384 px'te B0'ın ≈ 10× FLOP'u → tur payını tek başına aşar; katalog #5 ensemble kapsamında | Son tur (A9) |
| EffNet+ConvNeXt ensemble + TTA | A9/A8 | Son itme; makale katkısı değil | Son tur |

## Öldürülen / kapanmış kartlar (tur 3 başı)
- **Öldürülen:** **H04** öldü çünkü Δ5 −0.28 ≤ 0 (MEL AUC 3/3 düşüş, eksik uyum) → **H08** onu fotometrik işlemler çıkarılmış hâliyle (ve H05 ebeveyninde) dener.
  **H06** öldü çünkü Δb −0.44 ≤ +0.5 ve Δ5 −1.47 ≤ 0 (MEL AUC 3/3 düşüş, rosendahl iyileşmedi) → renk alanı tur 3'te dışarıda; H06b açılmadı.
- **Kapanan:** H01 (İNCELE-kapandı; tur-2 ebeveyni), H02 (TUT, ebeveyn değil), H03 (TUT-zayıf, ebeveyn değil), H05 (TUT-notlu; **tur-3 ebeveyni**).
- Kart id'leri H07–H08 kullanıldı; sonraki kart **H09**'dan başlar (düzeltmeler H07b/H08b). Ablasyon kolu A(a) kart id'si almaz (H05'e aittir).

---

# Tur 4

*hipotez-tasarimcisi · tur 4 · 2026-12-03 · ebeveyn: **K = `h05-abl-a-onbellek384-img224`** (val_bacc 0.7798 ± 0.0105, n=3; runs
`20261203-002821_h05-abl-a-onbellek384-img224_s0`, `20261203-005157_h05-abl-a-onbellek384-img224_s1`, `20261203-011449_h05-abl-a-onbellek384-img224_s2`;
s0/s1/s2 = 0.7820 / 0.7683 / 0.7890; son-5 0.7475 / 0.7530 / 0.7448) — **gerekçeli sapma, koşullu; yedek ebeveyn `h05-cozunurluk-384`** · harcanan ≈ 20.9 + tur3b ≈ 2.2
= 23.1 / 60 GPU-saat · kalan ≈ 36.9 GPU-saat / 3 tur (K5'e ≥ 8 ayrılır → tur 4–6 için ≈ 29; **tur-4 tavanı 8.0**) · 3/6 tur tamamlandı · **durma sayacı 1/2***

## Tur 3 kalemlerinin durumu (kapanış; `sonuclar/tahlil-tur3.md`)
- **H07** — ÖLDÜR (Δb −0.71, k 0/3; Δ5 −1.03; Δ5b −3.27; salınım söndü ama söndüğü seviye düşük; NLL–BAcc ayrışması). Çizelge ailesi tur 4'te dışarıda.
- **H08** — ÖLDÜR (ön-kayıtlı bütçe kapısı: ön-uçuş epoch oranı 1.516 > 1.5; **etkinlik ölçülmedi**).
- **A(a)** (= K) — E2 "kaynak ayrıntısı": Δ_kaynak (K − H01) +2.28 (3/3, p = 0.050), Δ_çöz (H05 − K) −0.81 (1/3) + "K > H05" notu. Kart değil; durma kuralına sayılmadı.
- Güç uzatması (tur3b: H05 s3,s4 + H01 s3,s4) koşuyor; sonucu tur-4 ebeveyn kapısının (a) ayağıdır.
- Tur 3'te TUT yok → **durma sayacı 1/2.**

## Ebeveyn kuralından gerekçeli sapma (kayıt) ve ebeveyn kapısı
Tur-3 kuralı (lafzen): "TUT yoksa ebeveyn H05 kalır (A(a)-E2 ve güç etiketi tahlilcinin tur-4 ebeveyn değerlendirmesine girdi olur)"; E2 maddesi: "K ucuz ebeveyn
adayı — ebeveyn değişikliği tahlilci/şef kararıdır, ayrı gerekçeyle". Uygulanan: **K** (tahlil-tur3 §6a önerisi; şef kararı `orkestrasyon_durumu.md` 2026-12-03 K4d tur3,
kullanıcının önceden verdiği onay politikasıyla). Gerekçe: (1) E2 — H05'in 384-girdi bileşeni BAcc'ye katkısız (−0.81, 1/3; son-5 +0.09); (2) K, H05'in BAcc'sine H05
süresinin **0.48×**'inde ulaşıyor (son-5'te eşit: 0.7484 / 0.7493) → kalan bütçede kart sayısı ≈ 2×; (3) K'nin ECE'si daha iyi (0.081 / 0.098); (4) H08'in maliyet sorusu
224 px'te yeniden açılabiliyor. **K'nin zayıf yanları (kayda):** n=3, seed std 1.05 (H05'in 2.1×'i); seçim iyimserliği 3.13 puan; MEL/BKL AUC'de H05'in 1.7 / 2.1 puan
gerisinde (makale MEL AUC'yi öne çıkarırsa bedel). **K'ye TUT etiketi verilmez; K'nin H05'e göre +0.81'i tur-4 ilerlemesi sayılmaz** (durma kuralı yalnız tur-4 kartlarının
K'ye göre Δb'siyle işler).

**Ebeveyn kapısı (ön-kayıtlı; betikle denetlenebilir; kartların tam aşamasından ÖNCE uygulanır):**
- (a) **Oturum kayması** (şef koşulu): d_H01 = ort(H01 s3, s4; tur3b) − ort(H01 s0–s2) = ort(H01 s3,s4) − 0.7570. **d_H01 > +1.0 puan → yedek ebeveyn H05.**
  Gerekçe: K s0–s2 ile H01 s3,s4 aynı VM'de (tur3-v2 / tur3b), H01 s0–s2 tur-1 VM'inde; d_H01 belirgin pozitifse Δ_kaynak'ın bir kısmı oturum etkisidir (tahlil-tur3 §2c M5).
  Güç notu: H01 seed std 1.78 → iki seed ortalamasının SE ≈ 1.26 → kayma yokken bile P(d_H01 > +1.0) ≈ 0.2; şef eşiği **değiştirilmedi**. Bilgi satırı (karar değil):
  d_H05 = ort(H05 s3,s4) − 0.7717; aynı yönde > +1.0 ise kayma kanıtı güçlenir, ters yöndeyse tahlilde not.
- (b) **K'nin n=5 konumu** (tahlil-tur3 §6a): K s3,s4 (tur4a, ilk tam iş) sonrası ort_{s=0..4}(K_s − H05_s) **≤ −0.5 puan → yedek ebeveyn H05.**
- (a) ve (b) geçerse ebeveyn **K**. (a) tur3b bitince (tur-4 kuyruğu kurulmadan) bilinir; (b) tur4a'daki K s3,s4'ten sonra, **tur4b'den (kartların tam aşaması) önce** uygulanır.
- **Yedek mod (ebeveyn H05):** yalnız **H09** koşulur (`h09-metadata-fuzyon-384`, `--img 384`; Δ'lar H05'e göre, s0/s1/s2 0.7682 / 0.7694 / 0.7774; ref `ebeveyn-h05-onucus`);
  **H10 ve H08b askıya alınır** (H10'un 0.255 eşiği 224 px çıktıya özgü; H08b'nin H05 üstündeki karşılığı H08'in kendisidir ve bütçeden öldü). Askıya alınan kartlar ölmüş
  sayılmaz; ebeveyn sonraki turda K'ye dönerse ön-kayıtlarıyla koşulabilir. Yedek mod (b) ile tetiklenirse H09 için yeni duman/ön-uçuş (`-384`) gerekir (+0.4).

## Tur 4 — iş kalemleri (öncelik sırasıyla)

| Sıra | Kalem | Tür | Tek değişiklik (K'ye göre) | Hedef hata | Beklenen Δb (kaynak) | Görülmemiş eşiği | P(TUT) | Maliyet GPU-saat (UZAT tavanı) | Skor = E[Δb]×P / GPU-saat |
|---|---|---|---|---|---|---|---|---|---|
| 0a | **K s3,s4** | güç + kapı (b) + UZAT ebeveyni — kart değil | aynı komut, yeni seed'ler | n=5 eşleşme (H01/H05 s3,s4) | — | — | — | 0.76 | zorunlu |
| 0b | **`baseline-onbellek384`** s0–s2 | **ADALET KOLU (M3) — kart değil, karar yok** | rakip baseline komutu aynen + `--onbellek onbellek_384` | "rakibi geçer" cümlesinin önbellek-eşit karşılaştırması | Δ_ö,rakip **+0.5 … +2.5** (yerel A(a)) | — | — | 1.1 (+0.71 s3,s4 koşullu) | zorunlu |
| 1 | **H09** ⚠ | A6 — metadata füzyonu | yaş/cinsiyet/konum dalı (Gessert 2020) + birleşik baş | Z2: MEL→NV %20.8 (K), yaş-bağımlı MEL kaçırma | **+0.5 … +2.5** (Gessert 2020 Tab. 1 B0 +1.6…+2.1; çıpa §5 0…+2) | Δb/Δ5 > +4.0 | ≈ 0.45 | 1.4 (2.2) | 1.3 × 0.45 / 1.4 ≈ **0.42** |
| 2 | **H10** | A3 — kırpma ölçeği | `--rrc-olcek 0.255,1.0` (mevcut kanca) | büyütülmüş-bulanık kırpmalar (tahlil-tur3 §2c M1), FixRes ölçek farkı | **−0.5 … +2.0** (yerel A(a) +2.28 → doğrusal dış değerleme ≤ +1.2; kütüphane A3; FixRes yön) | Δb/Δ5 > +4.0 | ≈ 0.30 | 1.4 (2.2) | 0.6 × 0.30 / 1.4 ≈ **0.13** |
| 3 | **H08b** *(koşullu)* | A3 — yalnız-geometrik RA | H08'in RA'sı, 224 px | Z2 + seçim gürültüsü (K en iyi − son-5 3.13) | **−0.5 … +1.5** (çıpa §5; kütüphane A3; yerel H04) | Δb/Δ5 > +4.0 | ≈ 0.25 | 2.0 (3.2) | 0.5 × 0.25 / 2.0 ≈ **0.06** |
| — | `ebeveyn-k-onucus` s0,s1 | ön-uçuş referans kolu | K komutu `--asama 2` | aşama-2 kapıları (`sure_orani`, `yon_vs`, `tavan`) | — | — | — | 0.16 | — |
| (ops.) | M3 çapraz değerlendirme | H05 ablasyon (c) — eğitimsiz | H01 ağırlıkları 384-önbellek val'inde, K ağırlıkları 256-önbellek val'inde | Δ_kaynak'ın değerlendirme-yolu payı (tahlil-tur3 §2c M3) | — | — | — | ≈ 0.1 (ağırlıklar Drive'daysa) | opsiyonel |

⚠ **KULLANICI ONAYI GEREKEN KART: H09** (protokol-sınırı: girdi kapsamı görüntü → görüntü + metadata; split/metrik/epoch/değerlendirme değişmez, yeni dosya okunmaz; ayrıntı
H09 başlığında). Otomatik koşmaz; karar şefindir (kullanıcının önceden verdiği onay politikası kapsamında). **H09 onaylanmazsa** tur 4 = H10 + H08b (H08b'nin bütçe kapısı
kendiliğinden rahatlar) ve P(tur 4'te hiç TUT yok) ≈ 0.53 olur. **H10, H08b, adalet kolu, K s3,s4, M3: onay gerekmez** (yalnız train artırması / mevcut komutlar / eğitimsiz değerlendirme).

## Adalet kolu `baseline-onbellek384` — ön-kayıtlı okuma (kart değil; karar üretmez)
*Gerekçe (tahlil-tur3 §6b): rakip baseline 3/3 koşumda **256 önbellekle** koştu; Karabiyik 2026 Tab. 4 protokolü orijinal 600×450'yi kullanıyor (KURULUM §3 #5) — 256 önbellek
rakibe karşı bir protokol sapmasıdır ve A(a) bu sapmanın etkisinin küçük olmadığını gösterdi (+2.28, LA ebeveyninde). 384 önbellek orijinal protokole 256'dan **daha yakındır**.*
- **Kol:** `baseline-onbellek384` = `scripts/rakip_kos.py` baseline komutu aynen (`--loss ce`, `--sampler yok`, `--aug standart`, `--img 224`, b32, Adam 1e-4 sabit, 20 ep,
  RRC 0.08–1.0 / flip / CJ 0.2) **+ `--onbellek <...>/onbellek_384`**; seed 0,1,2 (baseline 0.6929 / 0.6914 / 0.7040 ile eşleştirilmiş). Rakip koduna ve `rakip_kos.py`'ye
  dokunulmaz; sarmalayıcı yok (yalnız önbellek argümanı ve varyant adı farklı). Duman (1 seed, sağlık) → doğrudan aşama 3 (karar üretmediği için ön-uçuş yok).
- **Sağlık (geçersizlik, karar değil):** `rakip_config.json` `img` 224, `loss` ce, `onbellek_meta.kisa_kenar` 384 / [512, 384]; dönüşüm dizgeleri baseline ile bit-bit aynı; split
  sha256 aynı; tam süre oranı vs baseline (1 081 s) **1.0–1.4×** (beklenen ≈ 1.18; < 1.0 → 256 önbellek kullanılmış olabilir); val_bacc ∈ **[0.62, 0.80]** (çıpa YEŞİL bandı;
  0.80–0.84 → SARI, beklenti-ihlali teşhisi; > 0.84 → KIRMIZI; < 0.62 → hata soruşturması).
- **Tanımlar** (n=3, s∈{0,1,2}): B384_s; **Δ_ö,rakip** = ort_s(B384_s − baseline_s); **Δ_LA@384** = ort_s(K_s − B384_s); **LA_ref384_s** = B384_s'nin `val_pred.csv`'sine
  post-hoc LA τ=1 (log π train.csv'den; eğitim yok) uygulanmış BAcc; **ΔLA_ref384** = ort_s(K_s − LA_ref384_s). Hesap: ikincil betik (yalnız runs/ ve train.csv okur).
- **Beklenti (ön-kayıt):** Δ_ö,rakip **+0.5 … +2.5** (merkez +1.3). Gerekçe: A(a)'da kaynak payı +2.28 ve geri-ayar +5.23 (temsil kazancı); düz-CE baseline'da argmax BAcc
  önsel tarafından sınırlı (Z1, →NV kaçışı BAcc kaybının %52'si) → temsil kazancının BAcc'ye yansıyan kısmı LA ebeveynindekinden küçük olmalı. KURULUM §3 #5'in "küçük, yönü −"
  tahmini A(a) ile çürüdüğü için bu beklentinin kaynağı yalnız yerel ölçümdür (literatürde önbellek-çözünürlüğü ablasyonu yok). Δ_LA@384 **+3.5 … +7.0** (256'da H01 − baseline +6.09).
- **Etiket kuralı (makale iddiası; karar değil):**
  - **R1 "önbellek rakibe de yarıyor — protokol bulgusu (A12)":** Δ_ö,rakip ≥ +1.0 **ve** k ≥ 2/3 → makalede "önbellek çözünürlüğü sessiz bir karıştırıcıdır; rakip 384 önbellekle
    yeniden raporlanır".
  - **R2 "kaynak ayrıntısı LA ile etkileşimli":** Δ_ö,rakip ≤ +0.5 → "kaynak-ayrıntısı kazancı yalnız önseli düzeltilmiş modelde görünür" (etkileşim bulgusu).
  - **R3 "belirsiz":** diğer → s3,s4 (aşağıdaki kapıyla tur 4'te ya da K5'te) ve n=5'te kural bir kez yeniden uygulanır.
- **Bu kola bağlı iddialar (ön-kayıt):**
  1. **"Önerilen yöntem rakibi X puan geçiyor"** — 384 önbellekli her varyant (K, H05, H07, tur-4 kartları ve nihai kazanan) için **birincil Δ = V − B384** (aynı önbellek, aynı
     seed'ler, eşleştirilmiş). V − baseline(256) yalnız "önbellek farkı dahil" etiketiyle ikincil satırdır. **B384 koşulmadan bu cümle yazılmaz.**
  2. **"LA-kayıp katkısı" 384 önbellekte:** Δ_LA@384. Δ_LA@384 ≤ +0.5 → LA-kayıp katkısı yalnız 256 önbellekte iddia edilir; 384 için "önbellek katkısıyla ikame" notu.
  3. **"Eğitim-zamanı katkı / post-hoc LA'nın ötesi" 384'te:** ΔLA_ref384 ≥ +1.0 **ve** ≥ 2/3 seed pozitif → etiket; değilse "post-hoc eşik kaymasına eşdeğer".
  4. **Replikasyon kaydı değişmez** (baseline 256, YEŞİL, 0.6961); B384 ikinci bir rakip satırıdır, replikasyon kapısının yerine geçmez.
  5. Tur 1–2'nin 256 önbellekli kolları (baseline, H01–H04, H06) kendi aralarında adil kalır; K3.5 hata analizi 256 önbellekte yapılmıştır (not).
- **Kayıt:** leaderboard'da **"adalet"** etiketli; ebeveyn adayı değil; durma kuralına sayılmaz; `sonuclar/tahlil-tur4.md`'de ayrı bölüm; KURULUM §3 #5'e not önerisi (şef/rakip-kurucu
  yazar; bu ajan değiştirmez).
- **s3,s4:** tur 4'te yalnız bütçe kapısıyla (UZAT'lar ve H08b'den sonra, C + 0.71 ≤ 8.0), değilse K5'te (K5 "≥ 3 seed" şartı s0–s2 ile sağlanır; n=5 hedef).

## K s3,s4 — ön-kayıtlı okuma (kart değil)
- `h05-abl-a-onbellek384-img224` s3,s4 (aynı komut; tur 3'te duman + ön-uçuştan geçti → doğrudan aşama 3; tur-4 VM'i). Leaderboard n=5 havuzlar.
- **İddia gücü (E2 etiketi değişmez — M9; n=5'te yeniden uygulama yalnız E3 içindi):** Δ_kaynak₅ = ort_{0..4}(K − H01) ≥ +1.0 **ve** k ≥ 4/5 → "n=5'te tutarlı";
  +0.5 < Δ_kaynak₅ < +1.0 → "küçük etki"; ≤ +0.5 → "n=5'te doğrulanmadı" (makale cümlesi bu etiketle yazılır). Aynı satırda Δ_çöz₅ = ort(H05 − K) ve p (eşleştirilmiş, düzeltmesiz).
- Ebeveyn kapısı (b) bu koşumlarla hesaplanır. Not: K s0–s2 tur-3 VM'inde, K s3,s4 tur-4 VM'inde → oturum-arası; tahlilde ort(K s3,s4) − ort(K s0–s2) bilgi satırı.
- Tur-4 kartlarının UZAT ebeveyn seed'leri bunlardır (ek maliyet yok).

## M3 çapraz değerlendirme (opsiyonel; H05 ablasyon (c); eğitimsiz)
- Yalnız ağırlıklar Drive senkronunda varsa (H01: `MyDrive/isic34_sync`, K: `MyDrive/isic34_sync_tur3-v2`): H01 s0–s2 ckpt'leri `onbellek_384` val'inde, K s0–s2 ckpt'leri
  `onbellek_256` val'inde değerlendirilir (224 px, aynı `degerlendirme_donusumu`; yeni küçük betik, yalnız val okur; test'e dokunmaz).
- **Okuma:** Δ_değ = ort[(H01@384val − H01@256val), (K@384val − K@256val)] (BAcc). |Δ_değ| < 0.5 → "değerlendirme yolu payı ihmal edilebilir; Δ_kaynak eğitim tarafında
  (M1/M2)"; |Δ_değ| ≥ 1.0 → "M3 payı ölçüldü (Δ_değ)"; arası → "küçük". Karar üretmez; tahlil-tur4'te ve makale ablasyon tablosunda.

## Tur 4 bütçesi (ebeveyn K)

| Kalem | GPU-saat |
|---|---:|
| `onbellek_384` yeniden üretimi (VM yeniyse) | 0.15 |
| `ebeveyn-k-onucus` s0,s1 (3 ep) | 0.16 |
| K s3,s4 (2 × 1 365 s) | 0.76 |
| `baseline-onbellek384`: duman 0.03 + s0–s2 3 × ~1 275 s (baseline 1 081 s × 1.18) | 1.10 |
| H09: duman 0.03 + ön-uçuş 0.16 + 3 × ~0.40 | 1.40 |
| H10: duman 0.03 + ön-uçuş 0.16 + 3 × ~0.40 | 1.40 |
| H08b: duman 0.04 + ön-uçuş 0.25 + 3 × ~0.55 (**tam aşama koşullu**; süre türetimi H08b kartında) | 2.00 |
| M3 çapraz değerlendirme (opsiyonel) | 0.10 |
| **Toplam (UZAT'sız)** | **≈ 7.1** |
| Koşullu: UZAT — H09 / H10 s3,s4 (+0.8 her biri), H08b s3,s4 (+1.2) | aşağıdaki kurallar |
| Koşullu: `baseline-onbellek384` s3,s4 (+0.71) | yalnız C + 0.71 ≤ 8.0 |

- **Sert tavan 8.0 GPU-saat** (C = tur-4 kümülatif harcama, kuyruk günlüğünden; koşulmuş UZAT'lar dahil).
- **UZAT önceliği:** H09/H10 UZAT'ları H08b'nin tam aşamasından **önce** koşar; ikisi birden UZAT'ta ise Δb'si büyük olan önce (eşitlikte ucuz olan).
- **H08b bütçe kapısı (H08b kartındaki formülün kesin tanımı):** H08b tam aşaması yalnız **C + 1.65 + 0.8·u ≤ 8.0** ise başlar; C koşulmuş UZAT'ları içerir, u = UZAT bandında
  olup s3,s4'ü **henüz koşulmamış** H09/H10 sayısı (UZAT'lar önce koştuğundan normalde u = 0). Beklenen C (H09+H10 tam bitince) ≈ 5.2 → UZAT yok: 6.9 ✓; bir UZAT: 7.7 ✓;
  iki UZAT: 8.5 ✗. Geçmezse H08b tur 5'e ertelenir (ebeveyn değişmişse koşulmaz, yeni kart); ön-uçuş verisi etkinlik kanıtı sayılmaz.
- **H08b UZAT:** C + 1.2 ≤ 8.0 ise tur 4'te; değilse **durma-kritik istisna**: tur 4'te başka TUT yoksa (durma kararı bu UZAT'a bağlıysa) C ≤ **8.8**'e kadar izin verilir
  (kalan 36.9 − 8.8 = 28.1 → K5'in ≥ 8'i korunur); aksi halde tur 5'in ilk işi. Aynı istisna H09/H10'un ikinci UZAT'ı için de geçerlidir.
- **Yedek mod (ebeveyn H05) bütçesi:** 0.15 + `ebeveyn-h05-onucus` 0.3 + K s3,s4 0.76 + B384 1.1 + H09-384 2.8 ≈ **5.1** (UZAT +1.6 → 6.7).
- Tur sonrası kalan ≈ 29–30 GPU-saat / 2 tur; K5 için ≥ 8 (test yeniden-eğitimleri, B384 s3,s4 [koşulmadıysa], H09 TUT ise metadata'lı adalet kolu ~1.1, H05 ablasyon (b)).
- VM kaybı: koşum-başı Drive senkronu korunur; `onbellek_384` senkronlanmaz (~10 dk'da yeniden üretilir, `split_sha256` günlüğe).

## Durma sayacı uyarısı
- Sayaç **1/2**. **Tur 4'te K'ye göre Δb ≥ +0.5 olan bir TUT çıkmazsa sayaç 2/2 → döngü K5'e geçer** (tur 5–6 koşulmaz). Adalet kolu, K s3,s4 ve M3 sayılmaz.
- P(tur 4'te hiç TUT yok) ≈ (1 − 0.45)(1 − 0.30)(1 − 0.25) ≈ **0.29** (H08b koşulursa); H08b bütçeden ertelenirse ≈ 0.39; H09 onaylanmazsa ≈ 0.53.
- Bu yüzden tur 4 en büyük kalan hata kütlesini (MEL→NV) hedefleyen ve P(TUT)'u en yüksek kartla (H09) başlar; UZAT çözülmeden durma kararı verilmez (yukarıdaki istisna).
- K ebeveyninde eşleştirilmiş Δ std'si ≈ 1.0–1.5 puan (K − H01 seed farkları +2.97 / +2.63 / +1.24) → +1.0 TUT eşiği n=3'te gürültüye yakın; ara banttaki kartlar UZAT'a düşer
  (bütçesi tabloda). Eşikler tur 1–3 ile aynıdır (karşılaştırılabilirlik); gevşetilmedi.

## Neden bu sıra
1. **K s3,s4 ve adalet kolu önce (kart değil, turun başı).** K s3,s4 ebeveyn kapısının (b) ayağıdır — kartların tam aşaması ondan sonra başlar; ayrıca UZAT ebeveyn seed'leri.
   Adalet kolu makalenin tez cümlesini ("rakibi geçer") doğrudan belirler, ucuzdur (1.1) ve hiçbir kartın sonucuna bağlı değildir → VM kaybına karşı bilgi en erken alınır.
2. **H09 birinci (skor en yüksek: 0.42).** En büyük kalan hata kütlesi MEL→NV (%20.8) ve tur 1'den beri ertelenen en güçlü aday; yaş-bağımlı MEL kaçırma sinyali ölçülmüş
   (K3.5 §4). Literatür kazancı B0'da +1.6…+2.1 (Gessert 2020) ve mekanizması LA ile ikame değil, tamamlayıcı. Risk: modalite tembelliği ve test'e taşınma — maskeli
   değerlendirme ve metadata'lı adalet kolu ön-kayıtta. Onay gerektirmesi tek zayıf yanı.
3. **H10 ikinci (0.13).** Sıfır kod (mevcut kanca), maliyet ≈ K; doğrudan A(a)'nın ölçülmüş mekanizmasından türetilmiş tek-parametreli bir hamle; kazanç gelirse makaleye
   "kırpma dağılımı / kaynak ayrıntısı" ekseninde ikinci bir bulgu verir. Beklenti düşük tutuldu (çeşitlilik kaybı; K'nin zaten yüksek seçim iyimserliği); M1'in temiz testi
   değildir (kartta açık).
4. **H08b üçüncü ve koşullu (0.06).** Konu başlığının "güçlü augmentation" ayağının renk-dışı sınaması hâlâ açık (H08 sınanmadı). Mutlak maliyet 224'te yarıya iniyor ama süre
   oranı tahmini (1.35–1.69×) hâlâ yüksek ve risk (d) — afin yeniden örnekleme bulanıklığı K'nin kendi kazanç mekanizmasına ters. Bütçe kapısıyla, UZAT'lardan sonra koşar.
5. **Önsel-bağımsız ölçüt ve AUC çöküşü kuralı korunur** (tur 2–3 ile aynı eşikler).

## Tur 4 ortak karar protokolü (betikle denetlenebilir — `scripts/tur3_ikincil.py` tur-4 kopyası `--referans h05-abl-a-onbellek384-img224 --onucus-ref ebeveyn-k-onucus`)
- Δ'lar **K'ye göre**, aynı seed'lerle eşleştirilmiş (s0/s1/s2 → 0.7820 / 0.7683 / 0.7890; son-5 0.7475 / 0.7530 / 0.7448). UZAT'ta s3,s4 (tur4a K koşumları). Yedek modda H05'e göre.
- **TUT** = Δb ≥ +1.0 **ve** Δ5 ≥ +1.0 **ve** k ≥ 2 **ve** İNCELE değil **ve** AUC çöküşü yok.
- **ÖLDÜR** = Δb ≤ +0.5 **veya** Δ5 ≤ 0 **veya** AUC çöküşü **veya** ön-uçuş süre kapısı (`epoch_sure_ort_sn` / `ebeveyn-k-onucus`: H09 > 1.5×, H10 > 1.5×, **H08b > 2.0×** —
  H08b kartında mutlak bütçeden türetildi).
- **AUC çöküşü** = (ΔAUC_makro ≤ −1.0 puan **ve** k_AUC− ≥ 2) **veya** ΔAUC_MEL ≤ −2.5 puan — BAcc artsa bile ÖLDÜR. (K makro AUC seed std ≈ 0.18 puan → −1.0 muhafazakâr; eşik
  karşılaştırılabilirlik için değiştirilmedi.)
- **İNCELE** = Δb veya Δ5 > +4.0 (üç kartta da) **veya** ΔAUC_makro > +2.0 **veya** mutlak val_bacc > 0.84 **veya** (H09) metadata-tek val BAcc > 0.60.
- **UZAT** = ara bant → varyanta s3,s4 (ebeveyn K s3,s4); n=5'te bir kez; TUT değilse ÖLDÜR. Bütçe ve öncelik kuralları yukarıda.
- **İddia etiketleri (karar değil):** "temsil kazancı" (ΔAUC_makro > 0, ≥ 2/3 seed, **ve** Δ geri-ayar ≥ +1.0; K geri-ayar 0.7065); H09 "modalite tembelliği"; H10 "M1 ile uyumlu";
  H08b "renk-ipucu" (H04 ile yan yana). Bilgi satırları: ΔLA_ref (eski referans), ΔLA_ref384 (B384 geldikten sonra), **rakip satırı V − B384** (birincil) ve V − baseline (ikincil).
- **Zorunlu ikincil:** MEL recall / MEL→NV (K 0.639 / 20.8 %), DF recall / DF→NV (K 0.745 / 3.9 %; DF n=17 → 1 görüntü = 5.9 puan), en iyi − son-5 (K 3.13).
- **Ön-uçuş yalnız sağlık kapısıdır** (sıralama/budama yok; tahlil-tur2 §5). Oturum bilgisi: ort(`ebeveyn-k-onucus`) − A(a) ön-uçuşu (0.6740, tur-3 VM) farkı |…| > 3.0 puan
  → SARI not (ön-uçuş gürültüsü ≈ 2.4 puan std), karar değil.
- **Süre oranı tek tanım:** tam eğitim `egitim_sure_sn` oranı (K 1 365 s); ön-uçuş epoch oranı yalnız kapı içindir.
- **Birleştirme yok:** H09/H10/H08b tur 4'te birleştirilmez. Birden fazla TUT → tur 5'te açık **birleşim** kartı yalnız her biri tek başına TUT almışsa (H09 × H10 ortogonal:
  girdi kapsamı × kırpma dağılımı). **Sonraki ebeveyn** = en yüksek Δb'li TUT (eşitlikte ΔAUC_makro, sonra Δ5). H09 ebeveyn olursa sonraki tüm karşılaştırmalar çok-modludur;
  metadata'lı adalet kolu (H09 ablasyon a) K5'te zorunlu.
- **Durma kuralı:** tur-4 Δ = en iyi TUT kartın Δb'si (K'ye; yedek modda H05'e göre). TUT yoksa veya en iyi Δb < +0.5 → **sayaç 2/2 → K5**.

## Önerilen yürütme sırası (kuyruk; şef/deney-yurutucu)
0. **tur3b sonucu → kapı (a)** (yerel; tahlil-tur3 §7). Tetiklenirse yedek mod kuyruğu kurulur (H09-384 + adalet kolu + K s3,s4 [bilgi]).
1. `onbellek_384` yoksa üret (`onbellek_olustur.py --kisa-kenar 384`, değiştirilmeden; `split_sha256` günlüğe). H09 onaylanmışsa `scripts/tur4_metadata_tek.py` (CPU) kuyruktan önce.
2. Kuyruk **`tur4a`** (`kos --kademeli`; beklenti dosyası kuyruktan önce): dumanlar (H09 [onaylıysa], H10, H08b, `baseline-onbellek384`) → ön-uçuşlar (`ebeveyn-k-onucus` s0,s1;
   H09 s0,s1; H10 s0,s1; H08b s0,s1) → tam: **K s3,s4** → **`baseline-onbellek384`** s0–s2.
3. **Kapı (b)** (K n=5 vs H05) → ebeveyn kesinleşir.
4. Kuyruk **`tur4b`**: **H09** s0–s2 → **H10** s0–s2.
5. Mekanik kural (H09, H10 vs K; B384 okuması) → kuyruk **`tur4c`**: UZAT(lar) (öncelik Δb) → **H08b** s0–s2 (bütçe kapısı) → H08b UZAT (kapı/istisna) → B384 s3,s4 (C + 0.71 ≤ 8.0)
   → M3 çapraz değerlendirme (ağırlık varsa).
6. Her kuyruk sonunda runs paketi + Drive senkronu; `test_` Grep denetimi (şef).

## Tur 4'e alınmayan adaylar ve neden

| Aday | Aile | Neden şimdi değil | Ne zaman |
|---|---|---|---|
| K + 450 önbellek (ham piksel; "kaynak ayrıntısı 384'te doydu mu?") | A4/A12 | Doz-yanıt / ablasyon sorusu (kart değil); ≈ 8.3 GB disk ve CPU yükü K'den yüksek; tur-4 kart payı doldu | K5 ablasyon veya tur 5 (H10 M1'i desteklerse önceliği artar) |
| Temiz M1 testi (H01 vs K, ikisi de `--rrc-olcek 0.575,1.0`) | A12 | İki kol (~2.5 GPU-saat), iyileştirme değil mekanizma; H10 TUT alırsa ablasyon (b) | H10 TUT → tur 5 / K5 |
| EMA (ağırlık ortalaması) | A11 | H07: söndürülmüş çözüm BAcc'de sabit-lr tepelerinin altında kaldı; Z3 hedefinin değeri düştü | Bütçe kalırsa K5'e kadar |
| Etiket yumuşatma | A5 | Kalibrasyon hedefli; K'nin ECE'si zaten iyi (0.081); BAcc beklentisi küçük (+0.4, ImageNet) | Dışarıda |
| 384-girdili kartlar (H05 soyu) | A4 | E2: 384 girdi BAcc'ye katkısız; yalnız MEL/BKL AUC hikâyesi | K5 ablasyon (H05 (b) 320 px) |
| Çizelge varyantları (H07b) | A11 | H07 öldü (Δb −0.71, Δ5 −1.03; mekanizma ölçüldü) | Dışarıda |
| Renk alanı varyantları (fotometrik RA, SoG, H06b) | A3/A7 | H04 ve H06'da MEL AUC 3/3 düştü | Dışarıda (yalnız başarısız-deneme satırları) |
| A5 kayıp varyantları (focal, DRW, CB-β) | A5 | Önsel zaten düzeltildi; LA üstünde ikinci düzeltme | Dışarıda |
| EffNet+ConvNeXt ensemble + TTA | A9/A8 | Son itme; makale katkısı değil | Son tur / K5 |

## Öldürülen / kapanmış kartlar (tur 4 başı)
- **Öldürülen:** **H04** (Δ5 −0.28 ≤ 0), **H06** (Δb −0.44, Δ5 −1.47). **H07** öldü çünkü Δb −0.71 ≤ +0.5 ve Δ5 −1.03 ≤ 0 (0/3; söndürülmüş çözüm MEL/BKL recall'unu düşürdü)
  → çizelge ailesi tur 4'te yok. **H08** öldü çünkü ön-uçuş epoch süresi 1.516× > 1.5× (bütçe; **etkinlik ölçülmedi**) → **H08b** onu şu farkla dener: ebeveyn K (224 px, afin
  maliyeti 0.34× piksel), süre kapısı mutlak bütçeden türetildi (2.0× ⇔ ≈ 2.3 GPU-saat; H08'in 1.5×'i ⇔ ≈ 3.5 GPU-saat → yeni kapı mutlak olarak daha sıkı).
- **Kapanan:** H01 (İNCELE-kapandı), H02 (TUT, ebeveyn değil), H03 (TUT-zayıf), H05 (TUT-notlu; tur-3 ebeveyni; **"çözünürlük" iddiası E2 ile düştü** → "kaynak ayrıntısı"),
  A(a) = K (ablasyon; **tur-4 ebeveyni**, TUT etiketi yok).
- Kart id'leri **H09, H10, H08b** kullanıldı (H08b = H08 manipülasyonunun yeni maliyet koşulunda ilk etkinlik sınaması; H08 Sonuç bölümünde öngörülen ad). Sonraki yeni kart
  **H11**'den başlar (düzeltmeler H09b/H10b). Adalet kolu, K s3,s4 ve M3 çapraz değerlendirme kart id'si almaz.
