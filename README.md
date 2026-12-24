# İş Sağlığı ve Güvenliğinde Kişisel Koruyucu Donanımların YOLO Tabanlı Tespiti ve Model Performanslarının Karşılaştırılması

**Esma Nur Keleşoğlu** — Kocaeli Üniversitesi, Yazılım Mühendisliği Bölümü
**Yapay Sinir Ağları** dersi kapsamında dönem projesi olarak geliştirilmiştir (2026 Güz).

Bu çalışmada YOLOv5s ve YOLOv5m modelleri CHV (Color Helmet and Vest) veri
seti üzerinde **özdeş koşullarda** transfer öğrenme ile eğitilmiş ve
karşılaştırılmıştır. Referans alınan makale Wang ve arkadaşlarının 2021
tarihli *Fast Personal Protective Equipment Detection for Real Construction
Sites Using Deep Learning Approaches* çalışmasıdır; yöntem bu makaleden
alınmış, uygulama ve bütün ölçümler bu proje kapsamında kendi kodlarımla
yeniden yapılmıştır.

---

## 1. Ana sonuç

Test kümesi: 133 görüntü, 1084 nesne. Giriş 640x640, FP32.

| Metrik | YOLOv5s | YOLOv5m |
|---|---|---|
| Kesinlik (Precision) | 0.903 | 0.925 |
| Duyarlılık (Recall) | 0.842 | 0.845 |
| F1 | 0.872 | 0.883 |
| mAP@0.5 | 0.888 | 0.892 |
| mAP@0.5:0.95 | **0.505** | 0.500 |
| FPS (tek görüntü, çıkarım) | **65.4** | 45.7 |
| Ağırlık dosyası | **14.4 MB** | 42.2 MB |

**Bulgu:** İki model arasında pratik olarak anlamlı bir başarım farkı
yoktur. YOLOv5m yaklaşık üç kat büyük olmasına karşın mAP@0.5'te yalnızca
0.4 puan önde, mAP@0.5:0.95'te ise geridedir. Bu veri seti ölçeğinde
**YOLOv5s tercih edilmelidir.**

Nedeni kayıp eğrilerinden saptanmıştır: YOLOv5m'in doğrulama nesnelik
kaybı eğitim boyunca %21.8 artarken YOLOv5s'te bu artış %9.5'te kalmıştır.
Ek model kapasitesi genelleştirmeye değil, 1064 görüntülük eğitim kümesine
uyum sağlamaya harcanmaktadır.

**Tekrar koşusu.** Her iki model ikinci bir rastgelelik tohumuyla
(`seed = 1`) yeniden eğitilmiştir. Yalnızca tohum değişikliğinin yol açtığı
oynama 0.003–0.005 puandır; yani iki model arasındaki farkla aynı
büyüklüktedir. mAP@0.5:0.95'te hangi modelin önde olduğu tohuma göre
değişmektedir (seed 0: s önde, seed 1: m önde). Bu nedenle "iki model
eşdeğerdir" sonucu bir ihtiyat kaydı değil, ölçülmüş bir bulgudur.

| Metrik | v5s seed 0 | v5s seed 1 | v5m seed 0 | v5m seed 1 |
|---|---|---|---|---|
| mAP@0.5 | 0.888 | 0.883 | 0.892 | 0.892 |
| mAP@0.5:0.95 | 0.505 | 0.501 | 0.500 | 0.503 |

Ayrıntılı değerlendirme için `rapor/` dizinindeki rapora bakınız.

---

## 2. Çalışma süreci: nerede takıldım, ne düşündüm

Bu bölümü, sonuçların nasıl ortaya çıktığını ve yol boyunca verdiğim
kararları kayda geçirmek için yazdım. Çalışmanın düz bir çizgide
ilerlemediği yerler burada.

### 2.1 Donanım beni bir karara zorladı

Elimdeki GPU 4 GB belleğe sahip bir RTX 3050 Laptop. Referans makale batch
size 32 kullanıyor; bende 32 şöyle dursun, 16 bile sığmıyordu. Parti
boyutunu 16'ya çektiğimde bellek kullanımı 7.44 GB'a çıktı, sistem belleğe
taşma yaptı ve bir epoch 47 saniyeden **349 saniyeye** fırladı — yaklaşık
7.4 kat yavaşlama. Bu ölçümü yaptıktan sonra parti boyutunu 8'de sabitledim.

Burada önemli bir ayrıntı var: YOLOv5 `nbs=64` (nominal batch size) ile
**gradyan biriktirme** yapıyor, yani `accumulate = 64 / 8 = 8` adımda bir
ağırlık güncelliyor. Böylece etkin parti boyutu yine 64 oluyor. Ama toplu
normalleştirme (batch normalization) istatistikleri gerçek mini-parti
üzerinden, yani 8 örnekten hesaplanıyor. Dolayısıyla "etkin parti 64" demek
makaleyle tam eşdeğer koşul demek değil. Raporda bu farkı sapma olarak
ayrıca belirttim; gizlemek yerine yazmayı tercih ettim.

### 2.2 Kaybettiğim bir gün: Türkçe karakterli dosya yolu

Proje ilk başta içinde Türkçe karakter bulunan bir klasörün altındaydı.
Eğitim betiği açıklanamayan yerlerde çöküyordu. Sorunun kaynağının yol
kodlaması olduğunu anlayınca projeyi tamamen ASCII karakterlerden oluşan
bir yola (`ppe-yolo`) taşıdım. Derin öğrenme araç zincirlerinde bu klasik
bir tuzak ve hata mesajları bunu hiç ele vermiyor.

### 2.3 `CUDA error: resource already mapped`

Windows'ta eğitim ilk epoch'ta bu hatayla düşüyordu. Sebebi PyTorch'un
sabitlenmiş bellek (pinned memory) kullanımının bu sürücü/platform
bileşiminde veri yükleyici işçileriyle çakışması. Çözüm `PIN_MEMORY=false`
ortam değişkeni; eğitim betiği bunu kendisi ayarlıyor. Bu da yalnızca
denemeyle bulunabilen türden bir sorundu.

### 2.4 Veri setine güvenmeden önce doğruladım

Eğitime başlamadan önce beş ayrı denetim betiği yazdım (`01`–`05`).
Bunların en önemlisi **veri sızıntısı denetimiydi**: eğitim, doğrulama ve
test kümelerinde aynı veya birebir aynı görüntünün bulunup bulunmadığını
MD5 özetleriyle karşılaştırdım. Sonuç temizdi — sıfır bulgu. Bu denetimi
yapmasaydım sonuçların yüksek çıkması hâlinde bunun gerçek mi yoksa
sızıntı mı olduğunu bilemezdim.

Bu arada 4 görüntüde (`ppe_0097`, `ppe_0147`, `ppe_0173`, `ppe_0304`) eksik
JPEG sonlandırıcı tespit ettim; YOLOv5 bunları otomatik onardı, kayıt
altına aldım.

### 2.5 Makalenin bir sayısını yeniden üretemedim

Makale, nesne boyut dağılımını 408x408 girişte 3945 / 3587 / 1677
(küçük / orta / büyük) olarak veriyor. Aynı dağılımı elde etmeye çalıştım
ve **başaramadım**. Hem squash (2706 / 3684 / 2819) hem letterbox
(3345 / 3702 / 2162) ölçekleme denedim; üç sayıya aynı anda ulaşan bir
ölçek bulunamıyor. Gerekli ölçekleri tersten hesapladığımda büyük nesneler
için ~284², küçük nesneler için ~273², orta nesneler için ~460² gibi
birbiriyle tutarsız değerler çıkıyor. Makalede ölçekleme yönteminin
belirtilmemiş olması bunu doğrulanamaz kılıyor.

Bu bulguyu raporda sakladığım değil, açıkça yazdığım bir nokta. Çoğaltma
çalışmasının asıl değeri de burada: neyin tutmadığını söylemek.

### 2.6 Sonuçlar birbirine çok yakın çıkınca ne yaptım

İlk koşu bittiğinde iki model arasındaki fark mAP@0.5'te 0.004 puandı. İlk
tepkim "bir hata mı yaptım" oldu. Bunu anlamanın tek yolu farkın
**gürültüden büyük olup olmadığını ölçmekti**. Bu yüzden her iki modeli
ikinci bir rastgelelik tohumuyla baştan eğittim (toplam ~4 saat daha).

Sonuç çarpıcıydı: yalnızca tohumun değişmesi 0.003–0.005 puanlık oynama
yaratıyor — yani **model farkıyla aynı büyüklükte**. Üstelik mAP@0.5:0.95'te
hangi modelin önde olduğu tohuma göre değişiyor (seed 0'da s, seed 1'de m).
Bu koşu olmasaydı "YOLOv5m biraz daha iyi" gibi savunulamaz bir cümle
kurmuş olacaktım. Tek koşuya dayanarak model sıralaması yapmanın neden
yanlış olduğunu bu projede bizzat ölçerek öğrendim.

---

## 3. Blue helmet meselesi — yanlış çıkan hipotezim

Projedeki en öğretici kısım buydu, o yüzden ayrı bir başlık açıyorum.

Sınıf bazlı sonuçlara baktığımda `blue helmet` hem iki modelde de en düşük
AP değerine sahipti (0.823 / 0.781), hem de iki model arasındaki en büyük
fark buradaydı.

### 3.1 İlk hipotez: renk karışması

İlk aklıma gelen açıklama şuydu: *mavi kask diğer renklerle, özellikle
beyazla karışıyordur; aydınlatma ve gölge koşullarında mavi beyaza
yakınsayabilir.* Mantıklı görünüyordu.

**Hipotez çürüdü.** Karmaşıklık matrisinin `blue helmet` sütununa
baktığımda:

| Nereye gidiyor | YOLOv5s | YOLOv5m |
|---|---|---|
| Doğru (blue helmet) | 0.82 | 0.80 |
| White helmet olarak | 0.00 | 0.05 |
| **Arka plan (kaçırılmış)** | **0.16** | **0.16** |

Yani mavi kasklar beyaza karışmıyordu — **hiç görülmüyordu**. Kaybın
tamamına yakını renk karışmasından değil, nesnenin tespit edilememesinden
geliyordu. Yanlış bir açıklamayı veriye bakarak elemek, projede yaptığım en
değerli şeylerden biri oldu.

### 3.2 Gerçek sebep: nesne boyutu

Kaçırılan nesnelerin alanlarını ölçtüğümde tablo netleşti. 640 ölçeğinde,
`blue helmet` için:

| | Yakalanan (medyan alan) | Kaçırılan (medyan alan) | Oran |
|---|---|---|---|
| YOLOv5s | 1397 px² | 109 px² | **12.8 kat** |
| YOLOv5m | 1497 px² | 132 px² | 11.3 kat |

Kaçırılan mavi kasklar, yakalananların **on ikide biri** büyüklüğünde.
Bütün sınıflar arasındaki en keskin ayrım bu. Test kümesindeki 44 mavi
kaskın %47.7'si zaten küçük nesne kategorisinde.

Buna mimari bir sınır da ekleniyor: YOLOv5'in en ince tespit ızgarası
8 piksel adımlı (stride 8). Veri setindeki en küçük kutu 640 ölçeğinde
yaklaşık **2.9 x 3.6 piksele** denk geliyor — bu nesneler iyi bir modelle
değil, **daha yüksek çözünürlük veya ek bir tespit başlığıyla**
yakalanabilir. Mevcut mimaride kaçırılmaları beklenen davranıştır.

### 3.3 İkinci bir uyarı: örneklem çok küçük

Test kümesinde yalnızca **44 adet** `blue helmet` var. Bu, tek bir nesnenin
doğru ya da yanlış sınıflanmasının AP değerini yaklaşık 2.3 puan
oynatabileceği anlamına gelir.

İkinci tohum koşusu bu şüpheyi doğruladı. İlk koşuda YOLOv5m, bu sınıfta
YOLOv5s'in 4.2 puan gerisindeydi; ikinci koşuda **2.7 puan önüne geçti**:

| | seed 0 | seed 1 |
|---|---|---|
| YOLOv5s blue helmet AP@0.5 | 0.823 | 0.798 |
| YOLOv5m blue helmet AP@0.5 | 0.781 | 0.825 |

Yani "YOLOv5m mavi kaskta daha kötü" diye bir bulgu **yok**; ilk koşuda
öyle görünen şey tohum gürültüsüymüş. Eğer ikinci koşuyu yapmasaydım
raporuma yanlış bir bulgu yazmış olacaktım. Bu tablo, az örnekli sınıflarda
tek bir ölçümden sonuç çıkarmanın neden riskli olduğunun somut kanıtı.

### 3.4 Sınıf dengesizliği

Veri setinin kendisi dengesiz: 9209 nesnenin %42.2'si `person`, yalnızca
%5.5'i `blue helmet`. Küçük nesne oranları da sınıflar arasında çok
farklı — `person` için %1.9 iken `red helmet` için %40.7. Dolayısıyla
sınıflar arası AP karşılaştırmaları "hangi sınıf daha zor" sorusundan çok
"hangi sınıf daha küçük ve daha az örneklenmiş" sorusunu yansıtıyor.

---

## 4. Dizin yapısı

```
ppe-yolo/
├── README.md                 bu dosya
├── requirements.txt          paket surumleri
├── chv_local.yaml            YOLOv5 veri yapilandirmasi
│
├── data/CHV_dataset/         OZGUN veri seti (depoya dahil degil, bkz. 5.1)
│   ├── images/               1330 jpg
│   ├── annotations/          1330 txt
│   └── data split/           train/valid/test bolunme dosyalari
│
├── dataset/                  YOLOv5 dizin duzenine donusturulmus kopya
│   ├── images/{train,val,test}/     1064 / 133 / 133
│   └── labels/{train,val,test}/     1064 / 133 / 133
│
├── scripts/                  bu projede yazilan butun betikler
├── yolov5/                   Ultralytics YOLOv5 klonu (commit 97def9862e)
│
├── ciktilar/
│   ├── egitim/               egitim kosulari (agirliklar + egriler)
│   ├── degerlendirme/        test kumesi sonuclari
│   ├── ornek_tespit/         detect.py ciktilari
│   ├── sekiller/             rapordaki sekiller
│   └── loglar/               tum olcum loglari
│
└── rapor/
    ├── 220229011_rapor.docx  teslim edilen rapor (IEEE/SIU bicimi)
    └── 220229011_rapor.pdf   ayni raporun PDF ciktisi
```

Veri seti, YOLOv5 klonu ve sanal ortam bu depoya dahil **değildir** (bkz.
5.1). Eğitilmiş ağırlıklar ise depo yerine
[Releases](../../releases/tag/v1.0) altında yayımlanmıştır (bkz. 5.2).

---

## 5. Kurulum

Python 3.12 gerekir.

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows
# source .venv/bin/activate             # Linux / macOS

# PyTorch'u CUDA 12.8 dizininden kur (GPU icin sart):
pip install torch==2.11.0 torchvision==0.26.0 ^
    --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

GPU'nun görüldüğünü doğrulayın:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 5.1 Veri seti ve YOLOv5

İkisi de üçüncü taraflara ait olduğu için bu depoda yer almaz, ayrıca
indirilmeleri gerekir.

```bash
# CHV veri seti (makalenin yazarlarinin deposu)
git clone https://github.com/ZijianWang1995/ppe_detection

# YOLOv5 (bu projede kullanilan surum)
git clone https://github.com/ultralytics/yolov5
cd yolov5 && git checkout 97def9862e && cd ..
```

`chv_local.yaml` içindeki `path` alanı mutlak yol içerir; projeyi başka bir
dizine taşırsanız bu satırı güncelleyin.

### 5.2 Eğitilmiş ağırlıklar

Dört koşunun `best.pt` dosyaları depo boyutunu şişirmemek için
[**Releases → v1.0**](../../releases/tag/v1.0) altında yayımlanmıştır:

| Dosya | Model | Tohum |
|---|---|---|
| `yolov5s_chv_seed0_best.pt` | YOLOv5s | 0 |
| `yolov5m_chv_seed0_best.pt` | YOLOv5m | 0 |
| `yolov5s_chv_seed1_best.pt` | YOLOv5s | 1 |
| `yolov5m_chv_seed1_best.pt` | YOLOv5m | 1 |

Modeli yeniden eğitmeden denemek isterseniz bu dosyaları indirip
`detect.py` veya `val.py` ile doğrudan kullanabilirsiniz.

> **Dikkat:** Bu ağırlıklar YOLOv5'in COCO ön eğitimli ağırlıklarından ince
> ayarla türetildiği için **AGPL-3.0** kapsamındadır; deponun MIT lisansı
> yalnızca koda aittir (bkz. 11. bölüm).

---

## 6. Yeniden üretme adımları

Betikler sırayla çalıştırılmalıdır. 01–05 veri doğrulamasıdır ve eğitim
için zorunlu değildir, ancak raporun II. bölümündeki tabloları üretir.

| Betik | Ne yapar |
|---|---|
| `01_veri_kontrol.py` | Görüntü/etiket bütünlüğü, sınıf dağılımı |
| `02_kutu_kontrol.py` | Kutu koordinatlarının geçerliliği |
| `03_bolunme_kontrol.py` | Bölünme denetimi + MD5 ile veri sızıntısı kontrolü |
| `04_boyut_dagilimi.py` | Nesne boyut dağılımı |
| `05_ornek_cizim.py` | Örnek etiket görselleştirmesi |
| `06_yolo_yapisi.py` | `dataset/` dizin düzenini oluşturur (**eğitimden önce şart**) |
| `07_ornek_tespit_sekil.py` | Örnek tespit karşılaştırma şekilleri |
| `08_hata_analizi.py` | Kaçırılan nesnelerin boyut çözümlemesi (3.2'deki tablo) |
| `09_word_olustur.py` | Raporu SİU/IEEE Word şablonuna aktarır, şekilleri gömer |
| `10_teslim_paketi.py` | Teslim arşivini kurar |
| `12_ornek_video.py` | İki modelin test tahminlerini yan yana gösteren video üretir |

```bash
python scripts/06_yolo_yapisi.py        # once dizin duzenini olustur
```

### Eğitim

```bash
powershell -ExecutionPolicy Bypass -File scripts/egitim_calistir.ps1
```

Bu betik iki modeli **art arda ve özdeş ayarlarla** eğitir:
`--img 640 --batch 8 --epochs 100 --patience 30 --workers 2 --seed 0`

Süre: RTX 3050 Laptop (4 GB) üzerinde YOLOv5s ~54 dk, YOLOv5m ~71 dk.

> **Not:** Windows'ta `PIN_MEMORY=false` ortam değişkeni gereklidir;
> betik bunu kendisi ayarlar. Aksi hâlde
> `CUDA error: resource already mapped` hatası alınır (bkz. 2.3).

Eğitim varyansını ölçmek için ikinci bir tohumla koşu:

```bash
powershell -ExecutionPolicy Bypass -File scripts/egitim_seed1.ps1
```

### Değerlendirme

```bash
cd yolov5
python val.py --weights ../ciktilar/egitim/yolov5s_chv/weights/best.pt \
    --data ../chv_local.yaml --img 640 --batch 8 --task test --device 0 \
    --project ../ciktilar/degerlendirme --name yolov5s_test
```

Aynı komut `yolov5m_chv` için yinelenir. FPS ölçümü `--batch 1` ile yapılır.

### Örnek karşılaştırma videosu

```bash
cd yolov5
python detect.py --weights ../ciktilar/egitim/yolov5s_chv/weights/best.pt \
    --source ../dataset/images/test --img 640 --conf-thres 0.25 \
    --save-txt --save-conf --nosave \
    --project ../ciktilar/ornek_tespit --name yolov5s_tumtest
# (yolov5m icin ayni komut, --name yolov5m_tumtest)

cd ..
python scripts/12_ornek_video.py        # ffmpeg gerektirir
```

> **Not:** Video **gerçek zamanlı çıkarım değildir.** Kareler önceden
> üretilmiş durağan görüntülerdir; her kare okunabilsin diye 1.2 saniye
> ekranda tutulur. Üzerindeki FPS değerleri ayrı bir ölçümden gelir,
> videonun oynatma hızından değil.

---

## 7. Donanım ve ortam

| Bileşen | Değer |
|---|---|
| İşletim sistemi | Windows 11 |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 |
| CUDA / cuDNN | 12.8 / 9.19 |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GB |
| CPU | Intel Core i5-12450H |
| YOLOv5 | Ultralytics, commit `97def9862e` |
| Rastgelelik tohumu | 0 (ikinci koşu: 1) |

Hız ölçümleri bu donanıma özgüdür ve başka bir sistemde doğrudan
karşılaştırılamaz.

---

## 8. Sınırlılıklar

Bu çalışmanın neleri **gösteremediğini** açıkça yazmak, gösterdiklerini
yazmak kadar önemli.

**Bu bir iş güvenliği ihlali tespit sistemi değildir.** CHV veri seti
yalnızca nesne sınırlayıcı kutuları içerir; "kask takmayan kişi" gibi bir
ihlal etiketi barındırmaz. Model "burada bir kişi var" ve "burada bir kask
var" der; "bu kişi kask takmıyor" **demez**. Böyle bir sistem, donanım
tespitlerini kişi tespitleriyle ilişkilendiren ek bir eşleştirme aşaması
gerektirir ve bu aşama çalışmanın kapsamı dışındadır.

**Veri seti küçük.** 1330 görüntü, 9209 nesne. Eğitim kümesi 1064 görüntü.
YOLOv5m'in aşırı öğrenme eğilimi doğrudan bu ölçekle ilgilidir; daha büyük
bir veri setinde sonuç tersine dönebilir. Bu çalışmanın bulgusu "YOLOv5m
kötü bir modeldir" değil, "**bu veri seti ölçeğinde** ek kapasite karşılık
vermiyor"dur.

**Tek veri seti, tek sahne dağılımı.** Bütün ölçümler aynı veri setinin
test bölümünde yapıldı. Modellerin başka bir şantiyede, başka bir kamera
açısında veya başka ışık koşullarında nasıl davranacağı ölçülmedi.

**İki tohum istatistiksel olarak azdır.** Tohum varyansının büyüklüğünü
göstermeye yetti, ama güven aralığı kurmaya yetmez. Sağlam bir
karşılaştırma için en az 5 koşu gerekir.

**Az örnekli sınıflarda sonuçlar güvenilmezdir.** Test kümesinde
`blue helmet` için 44, `red helmet` için 50 nesne var. Bu sınıfların AP
değerleri tek tek nesnelere aşırı duyarlıdır (bkz. 3.3).

**Hız ölçümleri FP32 ve tek GPU içindir.** FP16, TensorRT veya ONNX ile
dağıtım ölçülmedi; gerçek bir sahada çalışan sistemin hızı bu sayılardan
farklı olacaktır.

**Makalenin bir ölçümü doğrulanamadı** (bkz. 2.5), bir koşulu ise tam
eşleştirilemedi (parti boyutu ve toplu normalleştirme, bkz. 2.1). Bu
nedenle çalışma makalenin birebir yeniden üretimi değil, **kısmi bir
çoğaltma çalışmasıdır**.

---

## 9. Bundan sonra yapılması gerekenler

Proje bu hâliyle bitmiş bir sistem değil, bir ölçüm çalışmasıdır.
Geliştirilmesi gereken yönleri önem sırasına göre yazıyorum.

1. **Küçük nesne sorununa doğrudan müdahale.** Bulguların en nettiydi
   (bkz. 3.2). Üç yol denenebilir: giriş çözünürlüğünü 640'tan 1280'e
   çıkarmak, mimariye stride 4 seviyesinde bir P2 tespit başlığı eklemek,
   veya küçük nesneler için kopyala-yapıştır veri artırması uygulamak.
   Hangisinin ne kadar kazandırdığı ölçülmelidir.
2. **Koşu sayısının artırılması.** En az 5 tohumla eğitip ortalama ve
   standart sapma raporlamak, "iki model eşdeğerdir" sonucunu bir güven
   aralığına oturtur.
3. **Kişi–donanım eşleştirme aşaması.** Sistemi gerçekten bir ihlal
   tespitine dönüştürmek için kask ve yelek kutularının hangi kişi kutusuna
   ait olduğunu belirleyen bir eşleştirme katmanı gerekir. Asıl uygulama
   değeri burada.
4. **Çapraz veri seti değerlendirmesi.** Modeli başka bir şantiye veri
   setinde test etmeden genelleme iddiası kurulamaz.
5. **Sınıf dengesizliğine yönelik çalışma.** Odaklı kayıp (focal loss),
   sınıf ağırlıklandırma veya az örnekli sınıflar için hedefli veri
   toplama.
6. **Dağıtım ölçümleri.** ONNX / TensorRT dönüşümü ve FP16 ile gerçek
   zamanlı çalışma koşullarında hız ve doğruluk ölçümü.
7. **Daha yeni mimarilerle karşılaştırma.** YOLOv8 ve sonrasıyla aynı
   protokolü tekrarlamak, "model büyütmek yerine mimari değiştirmek daha mı
   çok kazandırır" sorusunu yanıtlar.

---

## 10. Atıflar

### Referans makale

Bu çalışmanın yöntemi aşağıdaki makaleden alınmıştır. Uygulama ve bütün
ölçümler bana aittir; makalenin sonuçları raporda ayrı bir tabloda, kendi
sonuçlarımdan ayrılarak sunulmuştur.

> Z. Wang, Y. Wu, L. Yang, A. Thirunavukarasu, C. Evison ve Y. Zhao,
> "Fast Personal Protective Equipment Detection for Real Construction Sites
> Using Deep Learning Approaches," *Sensors*, c. 21, s. 10, 3478, 2021.
> doi: [10.3390/s21103478](https://doi.org/10.3390/s21103478)

```bibtex
@article{wang2021fast,
  title   = {Fast Personal Protective Equipment Detection for Real
             Construction Sites Using Deep Learning Approaches},
  author  = {Wang, Zijian and Wu, Yimin and Yang, Lichao and
             Thirunavukarasu, Arjun and Evison, Colin and Zhao, Yifan},
  journal = {Sensors},
  volume  = {21},
  number  = {10},
  pages   = {3478},
  year    = {2021},
  doi     = {10.3390/s21103478}
}
```

Makale **CC BY 4.0** lisansıyla açık erişimdir.

### Veri seti

CHV (Color Helmet and Vest) veri seti makalenin yazarları tarafından
yayımlanmıştır ve bu depoya dahil **değildir**:

- **CHV** — [ZijianWang1995/ppe_detection](https://github.com/ZijianWang1995/ppe_detection)

Makalenin bildirdiğine göre CHV'deki görüntüler iki açık veri setinden
derlenmiştir; onlara da atıf veriyorum:

- **GDUT-HWD** — [wujixiu/helmet-detection](https://github.com/wujixiu/helmet-detection/tree/master/hardhat-wearing-detection)
- **SHWD** — [njvisionpower/Safety-Helmet-Wearing-Dataset](https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset)

### Kullanılan model uygulaması

- **YOLOv5** — [ultralytics/yolov5](https://github.com/ultralytics/yolov5),
  bu çalışmada kullanılan sürüm: commit `97def9862e`.
  Ultralytics tarafından **AGPL-3.0** lisansıyla yayımlanmaktadır.

Ön eğitimli ağırlıklar COCO (Common Objects in Context) veri setinin
`train2017` bölümünde eğitilmiştir (118 287 görüntü, 80 sınıf).

---

## 11. Lisans

Bu depodaki kodlar, betikler ve çözümlemeler **MIT lisansı** altındadır
(bkz. [LICENSE](LICENSE)). Serbestçe kullanabilir, değiştirebilir ve
dağıtabilirsiniz; tek koşul telif bildiriminin korunmasıdır.

Lisans kapsamına girmeyen, üçüncü taraflara ait olan ve kendi koşulları
geçerli olan içerik:

| İçerik | Sahibi / Lisansı |
|---|---|
| CHV veri seti ve kaynak görüntüler | Wang ve ark. / GDUT-HWD / SHWD |
| Referans makale | Wang ve ark., CC BY 4.0 |
| YOLOv5 | Ultralytics, AGPL-3.0 |
| Proje raporu (`rapor/`) | Bana ait, akademik kullanım içindir |

YOLOv5 bu depoya dahil edilmemiştir; kurulum bölümündeki komutlarla ayrıca
klonlanması gerekir. Betiklerin tamamı YOLOv5'i komut satırından çağırır.
Tek istisna `scripts/07_ornek_tespit_sekil.py`: bu betik, `detect.py` ile
birebir aynı kutu renklerini ve etiket biçimini üretebilmek için
Ultralytics'in `Annotator` yardımcı sınıfını içe aktarır. Dolayısıyla bu
betiği çalıştırmak AGPL-3.0 lisanslı bir kütüphane gerektirir — bağımlılığın
lisansı burada ayrıca geçerlidir.
