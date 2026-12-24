# =============================================================================
# 06_yolo_yapisi.py
# AMAC: Veriyi YOLOv5'in bekledigi klasor yapisina kopyalamak.
#
# YOLOv5 ETIKETI NASIL BULUR?
#   Goruntu yolundaki "/images/" metnini "/labels/" ile DEGISTIRIR ve
#   uzantiyi .txt yapar:
#       dataset/images/train/ppe_0001.jpg
#    -> dataset/labels/train/ppe_0001.txt
#
#   Bu yuzden klasor adlari TAM OLARAK "images" ve "labels" olmali.
#   "annotations" dersek YOLOv5 hicbir etiket bulamaz, HATA DA VERMEZ --
#   sadece "0 labels found" der ve model bos ogrenir.
#
# NEDEN KOPYALIYORUZ, TASIMIYORUZ?
#   Ozgun veri seti (data/CHV_dataset) bozulmadan kalsin. Bir hata yaparsak
#   dataset/ klasorunu silip bastan uretebiliriz. Bilimsel calismada ham
#   veriye asla dokunulmaz.
# =============================================================================

import shutil          # dosya kopyalama
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
DATA = KOK / "data"
KAYNAK = DATA / "CHV_dataset"
SPLIT_DIR = KAYNAK / "data split"
HEDEF = KOK / "dataset"          # YOLO yapisinin kurulacagi yer

# Veri setindeki ad -> YOLOv5'in bekledigi ad
# DIKKAT: YOLOv5 dogrulama kumesini "val" olarak adlandirir, "valid" degil.
AD_ESLESMESI = {"train": "train", "valid": "val", "test": "test"}

# --- 1) ESKI YAPIYI TEMIZLE --------------------------------------------------
# Betigi ikinci kez calistirirsak eski dosyalar kalmasin, temiz baslayalim.
# Boylece betik "idempotent" olur: kac kez calistirilirsa calistirilsin
# ayni sonucu uretir. Tekrar uretilebilirlik icin onemli.
if HEDEF.exists():
    print(f"Mevcut {HEDEF.name}/ klasoru siliniyor...")
    shutil.rmtree(HEDEF)

# --- 2) KLASORLERI OLUSTUR ---------------------------------------------------
for yolo_ad in AD_ESLESMESI.values():
    (HEDEF / "images" / yolo_ad).mkdir(parents=True, exist_ok=True)
    (HEDEF / "labels" / yolo_ad).mkdir(parents=True, exist_ok=True)
    # parents=True : ara klasorleri de olustur
    # exist_ok=True: zaten varsa hata verme

# --- 3) DOSYALARI KOPYALA ----------------------------------------------------
toplam_goruntu = 0
toplam_etiket = 0

for veri_ad, yolo_ad in AD_ESLESMESI.items():

    split_dosyasi = SPLIT_DIR / f"{veri_ad}.txt"
    satirlar = [s.strip().replace("\\", "/")
                for s in split_dosyasi.read_text().splitlines() if s.strip()]

    g_sayi = 0
    e_sayi = 0

    for satir in satirlar:
        # satir ornegi: "CHV_dataset/images/ppe_1106.jpg"
        # Bu yol data/ klasorune gorecedir.
        kaynak_goruntu = DATA / satir

        # Ayni isimli etiketi annotations/ icinden bul
        ad = Path(satir).stem                       # "ppe_1106"
        kaynak_etiket = KAYNAK / "annotations" / f"{ad}.txt"

        # shutil.copy2: dosyayi kopyalar ve zaman damgasi gibi ust verileri korur
        shutil.copy2(kaynak_goruntu, HEDEF / "images" / yolo_ad / f"{ad}.jpg")
        g_sayi += 1

        if kaynak_etiket.exists():
            shutil.copy2(kaynak_etiket, HEDEF / "labels" / yolo_ad / f"{ad}.txt")
            e_sayi += 1

    print(f"{veri_ad:6} -> {yolo_ad:6}: {g_sayi:5} goruntu, {e_sayi:5} etiket")
    toplam_goruntu += g_sayi
    toplam_etiket += e_sayi

print(f"\nToplam: {toplam_goruntu} goruntu, {toplam_etiket} etiket")

# --- 4) DOGRULAMA ------------------------------------------------------------
# Kopyalama bittikten sonra DISKTEN tekrar sayiyoruz. Kopyalarken saydigimiz
# sayiya guvenmiyoruz -- gercekten yazildiklarini dogruluyoruz.
print("\nDISKTEN DOGRULAMA:")
hata = False
for yolo_ad in AD_ESLESMESI.values():
    g = len(list((HEDEF / "images" / yolo_ad).glob("*.jpg")))
    e = len(list((HEDEF / "labels" / yolo_ad).glob("*.txt")))
    print(f"   {yolo_ad:6}: images={g:5}  labels={e:5}  {'OK' if g == e else 'UYUSMUYOR!'}")
    if g != e:
        hata = True

print("\nSONUC:", "HATA VAR" if hata or toplam_goruntu != 1330 else "YAPI HAZIR")