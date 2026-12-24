# =============================================================================
# 07_ornek_tespit_sekil.py
# AMAC: Secilen test goruntuleri icin "gercek etiket / YOLOv5s tahmini /
#       YOLOv5m tahmini" ucluslerinden olusan karsilastirma sekilleri uretmek.
#
# NEDEN: Sayisal metrikler (mAP, precision, recall) modelin NE KADAR iyi
#        oldugunu soyler ama NASIL hata yaptigini gostermez. Gorsel ornekler
#        raporda hata turlerini somut olarak gostermemizi saglar.
#
# ON KOSUL: detect.py her iki model icin onceden calistirilmis olmali:
#   ciktilar/ornek_tespit/yolov5s/*.jpg
#   ciktilar/ornek_tespit/yolov5m/*.jpg
#
# CIKTI: ciktilar/sekiller/sekil7_ornek_tespitler.png
#        ciktilar/sekiller/sekil8_blue_helmet_kacirma.png
# =============================================================================

import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

# detect.py ile BIREBIR AYNI cizim araclarini kullanabilmek icin YOLOv5
# deposunu arama yoluna ekliyoruz. Boylece gercek etiket paneli ile tahmin
# panellerinde kutu renkleri, kalinliklari ve etiket bicimi ayni olur.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "yolov5"))
from ultralytics.utils.plotting import Annotator, colors  # noqa: E402

# ----------------------------------------------------------------------------
# 1) YOLLAR
# ----------------------------------------------------------------------------
KOK = Path(__file__).resolve().parent.parent      # ppe-yolo/
GORUNTU = KOK / "dataset" / "images" / "test"     # ozgun test goruntuleri
ETIKET = KOK / "dataset" / "labels" / "test"      # gercek etiketler (YOLO formati)
TESPIT = KOK / "ciktilar" / "ornek_tespit"        # detect.py ciktilari
SEKIL = KOK / "ciktilar" / "sekiller"             # uretilecek sekiller

SINIF_ADI = ["person", "vest", "blue helmet",
             "red helmet", "white helmet", "yellow helmet"]


# ----------------------------------------------------------------------------
# 2) YARDIMCI: gercek etiketleri goruntu uzerine ciz
# ----------------------------------------------------------------------------
def gercek_etiketi_ciz(goruntu_yolu: Path, etiket_yolu: Path) -> Image.Image:
    """YOLO formatindaki gercek kutulari goruntu uzerine cizer.

    YOLO etiket formati:  <sinif> <merkez_x> <merkez_y> <genislik> <yukseklik>
    Tum degerler 0-1 arasinda normalize edilmistir; piksele cevirmek gerekir.

    Cizim icin detect.py'nin kullandigi Annotator sinifi kullanilir; boylece
    gercek etiket paneli ile tahmin panelleri gorsel olarak ayni bicimde olur
    ve dogrudan karsilastirilabilir.
    """
    # cv2 goruntuyu BGR duzeninde okur; Annotator da BGR bekler.
    bgr = cv2.imread(str(goruntu_yolu))
    H, W = bgr.shape[:2]

    # Kutu kalinligini goruntu buyuklugune gore olcekle (detect.py'de 2 idi,
    # ancak orada goruntuler 640'a kuculmus halde cizilmiyor; burada ozgun
    # cozunurlukte calistigimiz icin olceklemek gerekiyor).
    kalinlik = max(2, round(0.0025 * max(W, H)))
    ciz = Annotator(bgr, line_width=kalinlik, example=str(SINIF_ADI))

    for satir in etiket_yolu.read_text().split("\n"):
        parca = satir.split()
        if len(parca) != 5:
            continue
        sinif = int(parca[0])
        mx, my, gen, yuk = (float(x) for x in parca[1:])

        # Normalize merkez-boyut gosteriminden piksel kose gosterimine gecis
        x1 = (mx - gen / 2) * W
        y1 = (my - yuk / 2) * H
        x2 = (mx + gen / 2) * W
        y2 = (my + yuk / 2) * H

        # colors(sinif, True) -> detect.py ile ayni renk
        ciz.box_label((x1, y1, x2, y2), SINIF_ADI[sinif],
                      color=colors(sinif, True))

    # Annotator BGR dondurur; PIL icin RGB'ye cevir.
    return Image.fromarray(cv2.cvtColor(ciz.result(), cv2.COLOR_BGR2RGB))


# ----------------------------------------------------------------------------
# 3) YARDIMCI: uc goruntuyu yan yana, basliklariyla birlestir
# ----------------------------------------------------------------------------
def satir_olustur(gorseller, basliklar, hedef_genislik=560):
    """Verilen gorselleri ayni yuksekliga olcekleyip yatay olarak birlestirir.

    Her gorselin ustune bir baslik seridi eklenir.
    """
    BASLIK_YUK = 34
    try:
        yazi_tipi = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        yazi_tipi = ImageFont.load_default()

    # Hepsini ayni genislige olcekle (en-boy orani korunarak)
    olcekli = []
    for g in gorseller:
        oran = hedef_genislik / g.width
        olcekli.append(g.resize((hedef_genislik, round(g.height * oran)),
                                Image.LANCZOS))

    satir_yuk = max(g.height for g in olcekli) + BASLIK_YUK
    tuval = Image.new("RGB", (hedef_genislik * len(olcekli), satir_yuk), "white")
    ciz = ImageDraw.Draw(tuval)

    for i, (g, baslik) in enumerate(zip(olcekli, basliklar)):
        x = i * hedef_genislik
        ciz.text((x + 8, 7), baslik, fill="black", font=yazi_tipi)
        tuval.paste(g, (x, BASLIK_YUK))
        # Sutunlari ayirmak icin ince dikey cizgi
        if i > 0:
            ciz.line([(x, 0), (x, satir_yuk)], fill="#CCCCCC", width=2)

    return tuval


# ----------------------------------------------------------------------------
# 3b) YARDIMCI: belirli bir sinifin bulundugu bolgeye yakinlastirma penceresi
# ----------------------------------------------------------------------------
def kirpma_penceresi(etiket_yolu: Path, boyut, hedef_sinif, pay=1.6):
    """Hedef sinifa ait tum kutulari kapsayan, paylandirilmis bir kirpma
    dikdortgeni dondurur.

    Kalabalik sahnelerde tum goruntuyu kucultunce kasklar okunamaz hale
    geliyor. Bu fonksiyon, ilgilendigimiz sinifin bulundugu bolgeye
    yakinlasmamizi saglar. Hicbir kutu yoksa None doner (kirpma yapilmaz).
    """
    W, H = boyut
    kutular = []
    for satir in etiket_yolu.read_text().split("\n"):
        p = satir.split()
        if len(p) == 5 and int(p[0]) == hedef_sinif:
            mx, my, gen, yuk = (float(x) for x in p[1:])
            kutular.append(((mx - gen / 2) * W, (my - yuk / 2) * H,
                            (mx + gen / 2) * W, (my + yuk / 2) * H))
    if not kutular:
        return None

    x1 = min(k[0] for k in kutular)
    y1 = min(k[1] for k in kutular)
    x2 = max(k[2] for k in kutular)
    y2 = max(k[3] for k in kutular)

    # Merkez etrafinda paylandir. Kasklar kucuk oldugundan en az bir taban
    # pencere boyutu uygula, yoksa asiri yakinlasip baglam kaybolur.
    # Pencere cok kucuk olursa kirpma sonrasi buyutme etiketleri devlestirir;
    # cok buyuk olursa kask gorunmez. Taban olarak goruntunun yarisini aliyoruz.
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    gen = max((x2 - x1) * pay, W * 0.50)
    yuk = max((y2 - y1) * pay, H * 0.50)

    # Pencere goruntuden buyuk olamaz; aksi halde PIL.crop sinirlarin disini
    # siyah doldurur ve sekilde bos bantlar olusur.
    gen = min(gen, W)
    yuk = min(yuk, H)

    # Pencereyi goruntu sinirlari icinde tut
    x1 = max(0, min(W - gen, mx - gen / 2))
    y1 = max(0, min(H - yuk, my - yuk / 2))
    return (round(x1), round(y1), round(x1 + gen), round(y1 + yuk))


# ----------------------------------------------------------------------------
# 4) YARDIMCI: birden cok satiri dikey olarak birlestir
# ----------------------------------------------------------------------------
def sekil_olustur(adlar, cikti_yolu, kirp_sinif=None):
    """Her ad icin bir 'gercek / v5s / v5m' satiri uretip hepsini birlestirir.

    kirp_sinif verilirse, uc panel de o sinifin bulundugu bolgeye AYNI
    pencereyle kirpilir. Ayni pencere kullanilmasi sarttir; aksi halde
    paneller karsilastirilabilir olmaz.
    """
    satirlar = []
    for ad in adlar:
        gercek = gercek_etiketi_ciz(GORUNTU / f"{ad}.jpg", ETIKET / f"{ad}.txt")
        s_tahmin = Image.open(TESPIT / "yolov5s" / f"{ad}.jpg").convert("RGB")
        m_tahmin = Image.open(TESPIT / "yolov5m" / f"{ad}.jpg").convert("RGB")

        if kirp_sinif is not None:
            pencere = kirpma_penceresi(ETIKET / f"{ad}.txt", gercek.size,
                                       kirp_sinif)
            if pencere:
                gercek = gercek.crop(pencere)
                s_tahmin = s_tahmin.crop(pencere)
                m_tahmin = m_tahmin.crop(pencere)

        satirlar.append(satir_olustur(
            [gercek, s_tahmin, m_tahmin],
            [f"(a) Gercek etiket - {ad}", "(b) YOLOv5s tahmini", "(c) YOLOv5m tahmini"],
        ))

    toplam_yuk = sum(s.height for s in satirlar) + 10 * (len(satirlar) - 1)
    tuval = Image.new("RGB", (satirlar[0].width, toplam_yuk), "white")
    y = 0
    for s in satirlar:
        tuval.paste(s, (0, y))
        y += s.height + 10

    tuval.save(cikti_yolu, quality=95)
    print(f"  kaydedildi: {cikti_yolu.name}  ({tuval.width}x{tuval.height})")


# ----------------------------------------------------------------------------
# 5) ANA AKIS
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    SEKIL.mkdir(parents=True, exist_ok=True)

    print("Sekil 7 uretiliyor (genel ornekler)...")
    sekil_olustur(["ppe_0540", "ppe_1122", "ppe_1327"],
                  SEKIL / "sekil7_ornek_tespitler.png")

    # Sekil 8: blue helmet KACIRMA ornekleri.
    # Bu goruntuler tahminle degil, olcumle secildi: test kumesindeki tum
    # blue helmet kutulari her iki modelin tahminleriyle IoU >= 0.5 olcutune
    # gore eslestirilmis, eslesmeyenler (kacirilanlar) belirlenmistir.
    #   ppe_0256 : 1 blue helmet, HER IKI model de TESPIT EDEMIYOR (kacirma).
    #              Ayni goruntudeki 2 beyaz kask %87-92 guvenle bulunuyor;
    #              yani sorun goruntu kalitesi degil, bu nesneye ozgu.
    #   ppe_0809 : 3 blue helmet'ten biri her iki modelde de YELLOW HELMET
    #              olarak siniflandiriliyor (yanlis sinif).
    # Iki farkli hata turunu yan yana gostermek icin secildiler.
    print("Sekil 8 uretiliyor (blue helmet hata ornekleri)...")
    sekil_olustur(["ppe_0256", "ppe_0809"],
                  SEKIL / "sekil8_blue_helmet_kacirma.png",
                  kirp_sinif=2)

    # Sekil 9: blue helmet'in BASARIYLA tespit edildigi ornek (karsilastirma
    # icin). Buyuk ve on planda oldugunda her iki model de sorunsuz buluyor.
    print("Sekil 9 uretiliyor (basarili blue helmet tespiti)...")
    sekil_olustur(["ppe_1122"],
                  SEKIL / "sekil9_blue_helmet_basarili.png",
                  kirp_sinif=2)

    print("BITTI")
