# =============================================================================
# 01_veri_kontrol.py
# AMAC: CHV veri setinin butunlugunu ve sinif dagilimini kontrol etmek.
# NEDEN: Egitim saatler suruyor. Eksik etiket veya bozuk sinif id'sini
#        egitimden ONCE yakalamazsak, saatler sonra cop sonuc aliriz.
#        Ayrica makale "1330 goruntu, 9209 nesne" diyor; bunu dogrulamadan
#        "makaledeki veri setini kullandik" diyemeyiz. Bu betik o kanittir.
# =============================================================================

from pathlib import Path          # Dosya yollarini isletim sisteminden bagimsiz yonetir.
                                  # Windows'ta "\", Linux/Colab'da "/" farkini kendisi halleder.
from collections import Counter   # Sayma islemi icin ozel sozluk. Olmayan anahtari
                                  # sorarsan hata vermez, 0 doner.

# --- 1) YOLLARI TANIMLA ------------------------------------------------------

# __file__  : su an calisan betigin yolu (scripts/01_veri_kontrol.py)
# .resolve(): kisayol/gorece yolu tam yola cevirir
# .parent   : bir ust klasor -> scripts/
# .parent   : bir ust daha   -> ppe-yolo/   (proje koku)
# Boylece betik HANGI klasorden calistirilirsa calistirilsin veriyi bulur.
# Sabit yol ("C:\\Users\\...") yazmiyoruz; ayni kod Colab'da da calissin diye.
KOK = Path(__file__).resolve().parent.parent

# Path nesnelerini "/" ile birlestirebiliriz. Bu string toplama degil,
# pathlib'in operator asiri yuklemesi (operator overloading).
VERI = KOK / "data" / "CHV_dataset"
GORUNTU_DIR = VERI / "images"
ETIKET_DIR = VERI / "annotations"

# Sinif isimleri. SIRA ONEMLI: listedeki indeks = etiket dosyasindaki sinif id'si.
# Bu sirayi annotations/README.md'den aldik. Karistirirsak tum analiz yanlis olur.
SINIFLAR = ["person", "vest", "blue helmet",
            "red helmet", "white helmet", "yellow helmet"]

# --- 2) GORUNTULERI LISTELE --------------------------------------------------

# glob("*.jpg") : klasordeki tum .jpg dosyalarini bulur.
# sorted(...)   : alfabetik siraya dizer. Siralama SART degil ama onemli:
#                 ayni kodu iki kez calistirdigimizda ayni sirayi versin diye.
#                 Bu "tekrar uretilebilirlik" (reproducibility) aliskanligidir.
goruntuler = sorted(GORUNTU_DIR.glob("*.jpg"))
print(f"Goruntu sayisi: {len(goruntuler)}")

# --- 3) SAYACLARI HAZIRLA ----------------------------------------------------

etiketsiz = []          # etiket dosyasi hic olmayan goruntulerin adlari
bos_etiket = []         # etiket dosyasi var ama ici bos olanlar
sinif_sayaci = Counter()  # hangi sinif id'sinden kac nesne var
toplam_nesne = 0        # veri setindeki toplam kutu (nesne) sayisi

# --- 4) HER GORUNTUYU DOLAS --------------------------------------------------

for g in goruntuler:

    # g.stem : dosya adinin uzantisiz hali -> "ppe_0000.jpg" icinden "ppe_0000"
    # YOLO'nun TEMEL KURALI: her goruntunun AYNI ISIMLI .txt etiketi olmali.
    # Bu eslesme bozulursa YOLO o goruntuyu "nesnesiz arka plan" sayar ve
    # HATA VERMEDEN yanlis ogrenir. Sessiz hatalar en tehlikelileridir.
    etiket = ETIKET_DIR / (g.stem + ".txt")

    if not etiket.exists():
        etiketsiz.append(g.name)
        continue        # Bu goruntu icin devam edecek bir sey yok, sonrakine gec.
                        # NOT: Burada raise ile programi DURDURMUYORUZ. Cunku kac
                        # tane sorunlu dosya oldugunu gormek istiyoruz, sadece
                        # ilkini degil. Tani koyarken once tum semptomlari topla.

    # read_text()   : dosyanin tamamini tek string olarak okur
    # splitlines()  : satirlara boler
    # if s.strip()  : bos satirlari eler. Dosya sonundaki "\n" yuzunden
    #                 splitlines() bazen bos eleman uretir; int("") cagirirsak
    #                 program cokerdi.
    satirlar = [s for s in etiket.read_text().splitlines() if s.strip()]

    if not satirlar:            # Bos liste Python'da False sayilir.
        bos_etiket.append(g.name)

    for s in satirlar:
        # Etiket satiri ornegi:  "0 0.512 0.433 0.108 0.291"
        #                         |   |     |     |     |
        #                    sinif id  x_c   y_c   w     h   (hepsi 0-1 arasi)
        # s.split()    : bosluklardan boler -> ['0','0.512','0.433','0.108','0.291']
        # [0]          : ilk eleman = sinif id'si (string)
        # int(...)     : sayiya cevir
        sinif_id = int(s.split()[0])

        sinif_sayaci[sinif_id] += 1   # Counter sayesinde anahtar yoksa 0'dan baslar
        toplam_nesne += 1

# --- 5) SONUCLARI YAZDIR -----------------------------------------------------

print(f"Etiket dosyasi olmayan goruntu: {len(etiketsiz)}")
print(f"Bos etiket dosyasi: {len(bos_etiket)}")
print(f"Toplam nesne sayisi: {toplam_nesne}")

print("\nSinif dagilimi:")

# enumerate(SINIFLAR): hem indeksi (i) hem degeri (ad) birlikte verir.
# i degeri ayni zamanda sinif id'si oldugu icin dogrudan sayaci sorgulayabiliyoruz.
for i, ad in enumerate(SINIFLAR):
    adet = sinif_sayaci[i]
    oran = 100 * adet / toplam_nesne

    # f-string hizalama:
    #   {ad:<14}   -> sola yasli, 14 karakter genislik (sutunlar duzgun gorunsun)
    #   {adet:>5}  -> saga yasli, 5 karakter genislik
    #   {oran:.1f} -> virgulden sonra 1 basamak
    print(f"  {i}  {ad:<14} {adet:>5}  (%{oran:.1f})")

# --- 6) BEKLENMEYEN SINIF ID'SI VAR MI? --------------------------------------

# Veri setinde 0-5 disinda bir sinif id'si varsa (ornegin 6), bu bozuk etikettir
# ve YOLO egitimde hata verir. Kume farki (set difference) ile buluyoruz:
#   sinif_sayaci'daki anahtarlar  -  beklenen {0,1,2,3,4,5}
beklenmeyen = set(sinif_sayaci) - set(range(len(SINIFLAR)))
print(f"\nBeklenmeyen sinif id: {sorted(beklenmeyen) if beklenmeyen else 'yok'}")