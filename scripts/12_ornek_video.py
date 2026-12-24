# -*- coding: utf-8 -*-
"""
12_ornek_video.py
-----------------
Test kumesindeki 133 goruntunun YOLOv5s ve YOLOv5m tahminlerini YAN YANA
gosteren bir karsilastirma videosu uretir.

NE GOSTERIR: Raporun ana bulgusu "iki model pratikte ayni basarimi veriyor"
idi. Bu video o bulgunun gorsel karsiligidir: iki panel kare kare
izlendiginde farkin ne kadar kucuk oldugu dogrudan gorulur.

NE GOSTERMEZ: Bu GERCEK ZAMANLI CIKARIM DEGILDIR. Kareler onceden
uretilmis duragan goruntulerdir; her kare okunabilsin diye 1.2 saniye
ekranda tutulur. Videodaki FPS degerleri ayri bir olcumden (rapor
Tablo XVII) gelir, videonun oynatma hizindan degil. Bu uyari videonun
ust seridinde de yazar.

KUTULAR NEDEN BURADA CIZILIYOR?
  detect.py kutulari OZGUN cozunurlukte cizer. Test kumesindeki
  goruntulerin genisligi 107 ile 6700 piksel arasinda degisiyor; bunlari
  ortak bir panele kucultunce etiket yazilari okunamaz hale geliyor.
  Bu yuzden goruntuyu once panel olcusune getirip kutulari BURADA,
  panel olceginde ciziyoruz. Cizim icin detect.py'nin kendi Annotator
  ve colors araclari kullaniliyor; renkler ve bicim birebir ayni.
  Kutu verisi modelden gelir, bu betik hicbir tahmin uretmez.

ON KOSUL: Her iki model icin detect.py tum test kumesinde --save-txt
--save-conf ile calistirilmis olmali:
  python detect.py --weights ciktilar/egitim/yolov5s_chv/weights/best.pt \
      --source dataset/images/test --img 640 --conf-thres 0.25 \
      --save-txt --save-conf --nosave \
      --project ciktilar/ornek_tespit --name yolov5s_tumtest
  (yolov5m icin ayni komut, --name yolov5m_tumtest)

CIKTI: ciktilar/ornek_tespit/karsilastirma_videosu.mp4

Calistirma:
  .venv\\Scripts\\python.exe scripts\\12_ornek_video.py
"""

import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "yolov5"))
from ultralytics.utils.plotting import Annotator, colors  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

GORUNTU_DIR = os.path.join(KOK, "dataset", "images", "test")
TAHMIN = {
    "s": os.path.join(KOK, "ciktilar", "ornek_tespit", "yolov5s_tumtest", "labels"),
    "m": os.path.join(KOK, "ciktilar", "ornek_tespit", "yolov5m_tumtest", "labels"),
}
CIKTI = os.path.join(KOK, "ciktilar", "ornek_tespit", "karsilastirma_videosu.mp4")

SINIF_ADI = ["person", "vest", "blue helmet", "red helmet",
             "white helmet", "yellow helmet"]

# --- Tuval olculeri ---
# Panel kutusu orani ~1.45 secildi: test goruntulerinin medyan en-boy
# orani 1.50 ve 133 goruntunun 105'i yatay. Boylece bos alan en aza iniyor.
GEN, YUK = 1920, 840
BASLIK_Y = 72
PANEL_BASLIK_Y = 46
ALT_Y = 56
PANEL_GEN = GEN // 2
GORUNTU_Y = YUK - BASLIK_Y - PANEL_BASLIK_Y - ALT_Y

KARE_SURE = 1.2          # her goruntunun ekranda kalma suresi (saniye)

ZEMIN = (18, 20, 24)
SERIT = (28, 32, 40)
SOL_RENK = (64, 160, 255)
SAG_RENK = (255, 150, 60)
BEYAZ = (240, 242, 245)
SOLUK = (150, 156, 165)
UYARI = (255, 205, 90)

YAZI = "C:/Windows/Fonts/segoeui.ttf"
YAZI_K = "C:/Windows/Fonts/segoeuib.ttf"


def font(kalin, punto):
    return ImageFont.truetype(YAZI_K if kalin else YAZI, punto)


def tahmin_oku(yol):
    """detect.py --save-txt --save-conf ciktisini okur.

    Satir bicimi:  <sinif> <x_merkez> <y_merkez> <genislik> <yukseklik> <guven>
    Degerler normalize ([0,1]); goruntu boyutundan bagimsizdir.
    """
    if not os.path.exists(yol):
        return []
    kutular = []
    for satir in open(yol, encoding="utf-8"):
        p = satir.split()
        if len(p) < 6:
            continue
        kutular.append((int(p[0]), *(float(x) for x in p[1:6])))
    return kutular


def panel_uret(goruntu_yol, tahmin_yol):
    """Goruntuyu panel olcusune getirir ve kutulari o olcekte cizer."""
    bgr = cv2.imread(goruntu_yol)
    if bgr is None:
        raise SystemExit(f"Goruntu okunamadi: {goruntu_yol}")
    y, x = bgr.shape[:2]

    kutu_gen, kutu_yuk = PANEL_GEN - 8, GORUNTU_Y - 8
    o = min(kutu_gen / x, kutu_yuk / y)
    yeni_x, yeni_y = max(1, int(x * o)), max(1, int(y * o))
    kucuk = cv2.resize(bgr, (yeni_x, yeni_y), interpolation=cv2.INTER_AREA)

    # Cizgi kalinligi panel olcusune gore; tum goruntulerde ayni okunurluk
    kalinlik = max(2, round(0.0022 * (yeni_x + yeni_y) / 2))
    ciz = Annotator(kucuk, line_width=kalinlik, example=str(SINIF_ADI))

    for sinif, xm, ym, g, yk, guven in tahmin_oku(tahmin_yol):
        x1 = (xm - g / 2) * yeni_x
        x2 = (xm + g / 2) * yeni_x
        y1 = (ym - yk / 2) * yeni_y
        y2 = (ym + yk / 2) * yeni_y
        ciz.box_label((x1, y1, x2, y2),
                      f"{SINIF_ADI[sinif]} {guven:.2f}",
                      color=colors(sinif, True))

    rgb = cv2.cvtColor(ciz.result(), cv2.COLOR_BGR2RGB)
    panel = Image.new("RGB", (kutu_gen, kutu_yuk), ZEMIN)
    panel.paste(Image.fromarray(rgb),
                ((kutu_gen - yeni_x) // 2, (kutu_yuk - yeni_y) // 2))
    return panel, len(tahmin_oku(tahmin_yol))


def kare_uret(ad, sira, toplam):
    """Tek bir karsilastirma karesi olusturur."""
    tuval = Image.new("RGB", (GEN, YUK), ZEMIN)
    c = ImageDraw.Draw(tuval)
    kok = os.path.splitext(ad)[0]
    goruntu_yol = os.path.join(GORUNTU_DIR, ad)

    # --- ust baslik seridi ---
    c.rectangle([0, 0, GEN, BASLIK_Y], fill=SERIT)
    c.text((28, 12),
           "Kişisel Koruyucu Donanım Tespiti — YOLOv5s ve YOLOv5m Karşılaştırması",
           font=font(True, 26), fill=BEYAZ)
    c.text((28, 44),
           "CHV test kümesi · 133 görüntü · giriş 640×640 · güven eşiği 0.25 · FP32",
           font=font(False, 17), fill=SOLUK)

    uyari = "Kare dizisi — gerçek zamanlı çıkarım değildir"
    u = c.textlength(uyari, font=font(False, 17))
    c.text((GEN - u - 28, 26), uyari, font=font(False, 17), fill=UYARI)

    # --- paneller ---
    ust = BASLIK_Y
    ust2 = BASLIK_Y + PANEL_BASLIK_Y
    sayilar = []
    for i, (anahtar, etiket, bilgi, renk) in enumerate((
            ("s", "YOLOv5s", "14.4 MB · 7.04 M parametre · 65.4 FPS", SOL_RENK),
            ("m", "YOLOv5m", "42.2 MB · 20.89 M parametre · 45.7 FPS", SAG_RENK))):
        x0 = i * PANEL_GEN
        panel, adet = panel_uret(goruntu_yol,
                                 os.path.join(TAHMIN[anahtar], kok + ".txt"))
        sayilar.append(adet)
        tuval.paste(panel, (x0 + 4, ust2 + 4))

        c.rectangle([x0, ust, x0 + PANEL_GEN, ust + PANEL_BASLIK_Y], fill=SERIT)
        c.rectangle([x0, ust, x0 + 6, ust + PANEL_BASLIK_Y], fill=renk)
        c.text((x0 + 22, ust + 9), etiket, font=font(True, 22), fill=renk)
        c.text((x0 + 130, ust + 14), bilgi, font=font(False, 15), fill=SOLUK)
        # Bu karede kac nesne bulundugu, panelin sag ustunde
        s = f"{adet} tespit"
        sg = c.textlength(s, font=font(True, 16))
        c.text((x0 + PANEL_GEN - sg - 22, ust + 14), s, font=font(True, 16), fill=BEYAZ)

    c.line([(PANEL_GEN, ust2), (PANEL_GEN, ust2 + GORUNTU_Y)], fill=SERIT, width=2)

    # --- alt bilgi seridi ---
    a0 = YUK - ALT_Y
    c.rectangle([0, a0, GEN, YUK], fill=SERIT)
    c.text((28, a0 + 17), ad, font=font(False, 19), fill=SOLUK)

    # Iki model ayni sayida nesne bulduysa bunu belirt (bulgunun gorsel ozeti)
    if sayilar[0] == sayilar[1]:
        orta = "iki model aynı sayıda nesne buldu"
        renk_o = SOLUK
    else:
        orta = f"tespit farkı: {abs(sayilar[0] - sayilar[1])}"
        renk_o = UYARI
    og = c.textlength(orta, font=font(False, 18))
    c.text(((GEN - og) / 2, a0 + 18), orta, font=font(False, 18), fill=renk_o)

    sayac = f"{sira} / {toplam}"
    sg = c.textlength(sayac, font=font(True, 19))
    c.text((GEN - sg - 28, a0 + 17), sayac, font=font(True, 19), fill=BEYAZ)
    c.rectangle([0, a0, int(GEN * sira / toplam), a0 + 3], fill=SOL_RENK)
    return tuval


def main():
    for d in TAHMIN.values():
        if not os.path.isdir(d):
            raise SystemExit(f"EKSIK KLASOR: {d}\n"
                             "Once detect.py --save-txt ile calistirilmali.")

    adlar = sorted(f for f in os.listdir(GORUNTU_DIR) if f.lower().endswith(".jpg"))
    if not adlar:
        raise SystemExit(f"Goruntu bulunamadi: {GORUNTU_DIR}")

    gecici = tempfile.mkdtemp(prefix="ppe_video_")
    try:
        print(f"{len(adlar)} kare uretiliyor...")
        for i, ad in enumerate(adlar, start=1):
            kare_uret(ad, i, len(adlar)).save(
                os.path.join(gecici, f"k{i:04d}.png"))
            if i % 25 == 0 or i == len(adlar):
                print(f"  {i}/{len(adlar)}")

        print("ffmpeg ile kodlaniyor...")
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", f"1/{KARE_SURE}",     # her kare 1.2 s ekranda
            "-i", os.path.join(gecici, "k%04d.png"),
            "-c:v", "libx264", "-preset", "slow", "-crf", "23",
            "-pix_fmt", "yuv420p",              # her oynaticida acilsin
            "-r", "25",
            "-movflags", "+faststart",
            CIKTI,
        ], check=True)
    finally:
        shutil.rmtree(gecici, ignore_errors=True)

    print(f"\nOlusturuldu: {CIKTI}")
    print(f"  kare       : {len(adlar)}")
    print(f"  sure       : {len(adlar) * KARE_SURE:.0f} saniye")
    print(f"  cozunurluk : {GEN}x{YUK}")
    print(f"  boyut      : {os.path.getsize(CIKTI) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
