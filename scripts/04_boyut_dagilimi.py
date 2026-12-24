# =============================================================================
# 04_boyut_dagilimi.py
# AMAC: Nesnelerin PIKSEL cinsinden boyut dagilimini hesaplamak ve rapora
#       girecek grafikleri uretmek.
#
# NEDEN GEREKLI:
#   Etiketlerdeki kutu boyutlari NORMALIZE (0-1 arasi). Bir kutunun
#   "0.05 genislik" degeri, goruntu 1920 piksel genisse 96 piksel,
#   640 piksel genisse 32 piksel eder. Yani gercek boyutu bilmek icin
#   GORUNTU BOYUTUNU okumamiz sart.
#
#   Kucuk nesneler nesne tespitinde en zor durumdur: CNN katmanlari
#   goruntuyu kucultur (downsampling), kucuk nesnenin ozellikleri
#   derin katmanlarda kaybolur. Veri setinde kucuk nesne orani yuksekse
#   mAP'nin dusuk kalmasi beklenir -- bu bir model hatasi degil, veri
#   zorlugudur. Raporda bunu ayirt edebilmemiz gerekiyor.
# =============================================================================

import matplotlib
matplotlib.use("Agg")   # "Agg" = ekrana pencere acmayan cizim motoru.
                        # Sadece dosyaya PNG yazacagiz. Bu satir olmazsa
                        # bazi sistemlerde betik pencere acmaya calisip takilir.
import matplotlib.pyplot as plt

from PIL import Image              # Pillow: goruntu kutuphanesi
from pathlib import Path
from collections import Counter, defaultdict

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data" / "CHV_dataset"
GORUNTU_DIR = VERI / "images"
ETIKET_DIR = VERI / "annotations"
SEKIL_DIR = KOK / "ciktilar" / "sekiller"
SEKIL_DIR.mkdir(parents=True, exist_ok=True)   # klasor yoksa olustur

SINIFLAR = ["person", "vest", "blue helmet",
            "red helmet", "white helmet", "yellow helmet"]

# Wu ve ark.'nin esikleri (kaynak makalede de bunlar kullanilmis).
# Alan PIKSEL KARE cinsinden.
KUCUK_ESIK = 32 * 32     # 1024  px^2
BUYUK_ESIK = 96 * 96     # 9216  px^2

KATEGORILER = ["kucuk", "orta", "buyuk"]

# YOLO egitimde tum goruntuleri bu boyuta getirir (letterbox: en-boy orani
# korunarak uzun kenar 640'a olceklenir, kalan bosluk gri ile doldurulur).
# Modelin GERCEKTE gordugu nesne boyutu budur. Ozgun cozunurlukteki olcum
# ise fotografin cekildigi kameranin cozunurlugune baglidir -- veri setinde
# 793 farkli cozunurluk oldugu icin bu olcum tutarsizdir.
HEDEF_BOYUT = 640

sinif_sayaci = Counter()                   # sinif -> adet
boyut_sayaci = Counter()                   # kategori -> adet
sinif_boyut = defaultdict(Counter)         # sinif -> (kategori -> adet)
goruntu_boyutlari = Counter()              # (G,Y) -> kac goruntu
boyut_sayaci_640 = Counter()               # 640 olceginde yeniden hesaplanan dagilim

for g in sorted(GORUNTU_DIR.glob("*.jpg")):
    etiket = ETIKET_DIR / (g.stem + ".txt")
    if not etiket.exists():
        continue

    # Image.open() goruntunun TUM piksellerini okumaz; once sadece basligi
    # okur. .size bilgisi baslikta oldugu icin bu islem cok hizlidir.
    # "with" blogu dosyayi islem bitince otomatik kapatir (1330 dosya
    # acip kapatacagiz, acik kalirlarsa isletim sistemi limiti dolar).
    with Image.open(g) as im:
        G, Y = im.size          # G = genislik (width), Y = yukseklik (height)

    goruntu_boyutlari[(G, Y)] += 1

    for satir in etiket.read_text().splitlines():
        if not satir.strip():
            continue

        parcalar = satir.split()
        sinif_id = int(parcalar[0])

        # parcalar[1] = x_merkez, [2] = y_merkez  -> boyut icin gerekmiyor
        # parcalar[3] = genislik, [4] = yukseklik -> normalize degerler
        g_norm = float(parcalar[3])
        y_norm = float(parcalar[4])

        # NORMALIZE -> PIKSEL donusumu:
        g_px = g_norm * G
        y_px = y_norm * Y
        alan = g_px * y_px          # kutunun piksel kare cinsinden alani

        # Kategoriye ayir
        if alan <= KUCUK_ESIK:
            kategori = "kucuk"
        elif alan < BUYUK_ESIK:
            kategori = "orta"
        else:
            kategori = "buyuk"

        sinif_sayaci[sinif_id] += 1
        boyut_sayaci[kategori] += 1
        sinif_boyut[sinif_id][kategori] += 1

        # --- Ayni nesneyi bir de 640 olceginde olc ---
        # Letterbox olcegi: uzun kenar 640 olacak sekilde kucultme carpani.
        # Ornek: 1200x800 goruntu -> olcek = 640/1200 = 0.533
        olcek = HEDEF_BOYUT / max(G, Y)

        # DIKKAT: alan iki boyutlu oldugu icin olcek KARESI ile kuculur.
        # 0.533 olcek -> alan 0.533^2 = 0.284 katina iner.
        alan_640 = (g_px * olcek) * (y_px * olcek)

        if alan_640 <= KUCUK_ESIK:
            boyut_sayaci_640["kucuk"] += 1
        elif alan_640 < BUYUK_ESIK:
            boyut_sayaci_640["orta"] += 1
        else:
            boyut_sayaci_640["buyuk"] += 1

toplam = sum(boyut_sayaci.values())

# --- SONUCLARI YAZDIR --------------------------------------------------------

print(f"Toplam nesne: {toplam}")
print(f"Farkli goruntu cozunurlugu sayisi: {len(goruntu_boyutlari)}")
print("\nEn sik 5 cozunurluk:")
for (G, Y), adet in goruntu_boyutlari.most_common(5):
    print(f"   {G:5} x {Y:5}  -> {adet:4} goruntu")

print("\nBOYUT DAGILIMI (Wu ve ark. esikleri)")
print(f"   kucuk (<= 32^2 px)   : {boyut_sayaci['kucuk']:5}  (%{100*boyut_sayaci['kucuk']/toplam:.1f})")
print(f"   orta  (32^2 - 96^2)  : {boyut_sayaci['orta']:5}  (%{100*boyut_sayaci['orta']/toplam:.1f})")
print(f"   buyuk (>= 96^2 px)   : {boyut_sayaci['buyuk']:5}  (%{100*boyut_sayaci['buyuk']/toplam:.1f})")

print("\nBOYUT DAGILIMI - 640x640 AG GIRIS OLCEGINDE")
for k in KATEGORILER:
    print(f"   {k:<6}: {boyut_sayaci_640[k]:5}  (%{100*boyut_sayaci_640[k]/toplam:.1f})")
print("   (Kaynak makale bildirimi: kucuk ~3945, orta 3587, buyuk 1677)")

print("\nSINIF BAZINDA KUCUK NESNE ORANI")
for i, ad in enumerate(SINIFLAR):
    top = sinif_sayaci[i]
    kucuk = sinif_boyut[i]["kucuk"]
    print(f"   {ad:<14} {kucuk:5}/{top:<5} = %{100*kucuk/top:.1f}")

# --- SEKIL 1: SINIF DAGILIMI -------------------------------------------------

adlar = SINIFLAR
degerler = [sinif_sayaci[i] for i in range(len(SINIFLAR))]

fig, ax = plt.subplots(figsize=(8, 4.5))        # figsize = (genislik, yukseklik) inc
cubuklar = ax.bar(adlar, degerler, color="#4C72B0")

# Her cubugun ustune sayiyi yaz
for cubuk, deger in zip(cubuklar, degerler):
    ax.text(cubuk.get_x() + cubuk.get_width() / 2,   # yatay merkez
            cubuk.get_height() + 40,                  # cubugun biraz ustu
            str(deger), ha="center", fontsize=9)

ax.set_ylabel("Nesne sayisi")
ax.set_title("CHV veri seti - sinif dagilimi (toplam 9209 nesne)")
plt.xticks(rotation=20, ha="right")   # etiketler ust uste binmesin
plt.tight_layout()                    # kenar bosluklarini otomatik ayarla
plt.savefig(SEKIL_DIR / "sekil1_sinif_dagilimi.png", dpi=200)
plt.close()

# --- SEKIL 2: SINIF x BOYUT (YIGILMIS CUBUK) ---------------------------------
# Yigilmis cubuk: her sinif icin kucuk/orta/buyuk oranlari ust uste.
# Hangi sinifin daha cok kucuk nesneden olustugunu tek bakista gosterir.

kucukler = [sinif_boyut[i]["kucuk"] for i in range(len(SINIFLAR))]
ortalar  = [sinif_boyut[i]["orta"]  for i in range(len(SINIFLAR))]
buyukler = [sinif_boyut[i]["buyuk"] for i in range(len(SINIFLAR))]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(adlar, kucukler, label="kucuk (<=32^2)", color="#C44E52")
# bottom= : bu cubugu bir oncekinin USTUNE yerlestir
ax.bar(adlar, ortalar, bottom=kucukler, label="orta (32^2-96^2)", color="#DD8452")
alt_toplam = [k + o for k, o in zip(kucukler, ortalar)]
ax.bar(adlar, buyukler, bottom=alt_toplam, label="buyuk (>=96^2)", color="#55A868")

ax.set_ylabel("Nesne sayisi")
ax.set_title("Sinif bazinda nesne boyut dagilimi")
ax.legend()
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(SEKIL_DIR / "sekil2_boyut_dagilimi.png", dpi=200)
plt.close()

print(f"\nGrafikler kaydedildi: {SEKIL_DIR}")