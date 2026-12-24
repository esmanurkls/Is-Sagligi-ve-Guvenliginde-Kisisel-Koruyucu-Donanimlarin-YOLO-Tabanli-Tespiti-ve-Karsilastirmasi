# =============================================================================
# 02_kutu_kontrol.py
# AMAC: Etiket dosyalarindaki kutu koordinatlarinin gecerliligini denetlemek.
#
# YOLO etiket formati:  <sinif_id> <x_merkez> <y_merkez> <genislik> <yukseklik>
# Ornek satir:          0 0.512 0.433 0.108 0.291
#
# ONEMLI: Koordinatlar PIKSEL DEGIL, NORMALIZE degerlerdir. Yani goruntu
# genisligine/yuksekligine bolunmus hallleridir ve [0, 1] araliginda olmalidir.
# Bu sayede ayni etiket, goruntu yeniden boyutlandirilsa bile gecerli kalir
# (YOLO tum goruntuleri 640x640'a cevirecek).
#
# Ayrica <x_merkez> kutunun SOL UST kosesi degil, MERKEZIDIR. Bu, YOLO'ya
# ozgudur; Pascal VOC gibi formatlar kose koordinati kullanir. Karistirirsak
# tum kutular kayar.
# =============================================================================

from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
ETIKET_DIR = KOK / "data" / "CHV_dataset" / "annotations"

# Kayan noktali sayilarda kucuk yuvarlama hatalari olabilir. Ornegin bir kutu
# goruntu kenarina tam dayaniyorsa 1.0000001 gibi bir deger cikabilir. Bunu
# "bozuk" saymak haksizlik olur. Bu yuzden kucuk bir tolerans tanimliyoruz.
TOLERANS = 1e-6

# --- Hata kovalari. Her bozukluk turunu AYRI topluyoruz ki hangi sorunun
#     kac kez oldugunu gorelim; tek bir "hata var" sayisi yeterli bilgi vermez.
hatali_alan_sayisi = []   # satirda 5 sayi yok
sayiya_cevrilemeyen = []  # "abc" gibi bozuk deger
aralik_disi = []          # 0-1 araligi disinda
sifir_alanli = []         # genislik veya yukseklik 0
tasan_kutu = []           # merkez+yari_boyut goruntu disina tasiyor

toplam_satir = 0

# Istatistik icin: en kucuk/en buyuk kutu boyutlari
en_kucuk_genislik = 1.0
en_kucuk_yukseklik = 1.0

for etiket in sorted(ETIKET_DIR.glob("*.txt")):
    for satir_no, satir in enumerate(etiket.read_text().splitlines(), start=1):

        if not satir.strip():       # bos satirlari atla
            continue

        toplam_satir += 1
        parcalar = satir.split()

        # --- Kontrol 1: satirda tam olarak 5 alan var mi? ---
        if len(parcalar) != 5:
            hatali_alan_sayisi.append((etiket.name, satir_no, satir))
            continue

        # --- Kontrol 2: son 4 alan sayiya cevrilebiliyor mu? ---
        try:
            x_c, y_c, g, y = map(float, parcalar[1:])
        except ValueError:
            # try/except kullaniyoruz cunku float("abc") hata firlatir ve
            # program coker. Biz cokmek yerine not alip devam etmek istiyoruz.
            sayiya_cevrilemeyen.append((etiket.name, satir_no, satir))
            continue

        # --- Kontrol 3: degerler [0, 1] araliginda mi? ---
        if not all(-TOLERANS <= d <= 1 + TOLERANS for d in (x_c, y_c, g, y)):
            aralik_disi.append((etiket.name, satir_no, (x_c, y_c, g, y)))

        # --- Kontrol 4: kutunun alani sifir mi? ---
        # Genislik veya yukseklik 0 ise bu bir kutu degil, bir cizgi/noktadir.
        # IoU hesabinda birlesim alani 0 cikarsa sifira bolme olusur.
        if g <= 0 or y <= 0:
            sifir_alanli.append((etiket.name, satir_no, (g, y)))

        # --- Kontrol 5: kutu goruntu sinirlarini asiyor mu? ---
        # Merkez + yarim genislik = sag kenar. Bu 1'i gecerse kutu disari tasmis.
        sol   = x_c - g / 2
        sag   = x_c + g / 2
        ust   = y_c - y / 2
        alt   = y_c + y / 2
        if sol < -TOLERANS or sag > 1 + TOLERANS or ust < -TOLERANS or alt > 1 + TOLERANS:
            tasan_kutu.append((etiket.name, satir_no, round(sol, 4), round(sag, 4),
                               round(ust, 4), round(alt, 4)))

        # --- Istatistik: en kucuk kutuyu takip et ---
        en_kucuk_genislik = min(en_kucuk_genislik, g)
        en_kucuk_yukseklik = min(en_kucuk_yukseklik, y)

# --- SONUCLARI YAZDIR ---------------------------------------------------------

print(f"Incelenen toplam etiket satiri: {toplam_satir}")
print()
print(f"5 alandan farkli satir     : {len(hatali_alan_sayisi)}")
print(f"Sayiya cevrilemeyen deger  : {len(sayiya_cevrilemeyen)}")
print(f"[0,1] araligi disinda      : {len(aralik_disi)}")
print(f"Sifir alanli kutu          : {len(sifir_alanli)}")
print(f"Goruntu disina tasan kutu  : {len(tasan_kutu)}")
print()
print(f"En kucuk kutu genisligi    : {en_kucuk_genislik:.6f}")
print(f"En kucuk kutu yuksekligi   : {en_kucuk_yukseklik:.6f}")

# Sorun varsa ilk birkac ornegi goster. Sayiyi bilmek yetmez; NE kadar
# bozuk oldugunu gormemiz lazim ki duzeltilebilir mi karar verelim.
def ornek_goster(baslik, liste, adet=5):
    if liste:
        print(f"\n--- {baslik} (ilk {min(adet, len(liste))} ornek) ---")
        for kayit in liste[:adet]:
            print("   ", kayit)

ornek_goster("Aralik disi", aralik_disi)
ornek_goster("Sifir alanli", sifir_alanli)
ornek_goster("Tasan kutu", tasan_kutu)

print("\nSONUC:", "TEMIZ" if not (hatali_alan_sayisi or sayiya_cevrilemeyen
      or aralik_disi or sifir_alanli or tasan_kutu) else "SORUN VAR - yukariya bak")