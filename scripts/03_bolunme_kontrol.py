# =============================================================================
# 03_bolunme_kontrol.py
# AMAC: train/valid/test bolunmelerinin tutarliligini ve VERI SIZINTISI
#       olup olmadigini denetlemek.
#
# VERI SIZINTISI NEDIR?
#   Egitim kumesindeki bir ornegin test kumesinde de bulunmasi. Model o
#   ornegi ezberler, testte "bilir" ve basari olcumu sahte sekilde yukselir.
#   Bu durum fark edilmezse tum deneysel sonuclar gecersiz olur.
#
#   Bu yuzden bu kontrolu EGITIMDEN ONCE yapiyoruz. Egitimden sonra fark
#   edersek tum deneyleri bastan yapmamiz gerekir.
# =============================================================================

import hashlib                      # Dosya icerigi parmak izi (hash) icin
from pathlib import Path
from collections import defaultdict  # Olmayan anahtari sorunca otomatik bos
                                     # liste olusturan sozluk

KOK = Path(__file__).resolve().parent.parent
DATA = KOK / "data"
SPLIT_DIR = DATA / "CHV_dataset" / "data split"
GORUNTU_DIR = DATA / "CHV_dataset" / "images"

BOLUM_ADLARI = ["train", "valid", "test"]

# --- 1) BOLUNME DOSYALARINI OKU ----------------------------------------------
# Bu dosyalarin her satiri bir goruntu yolu icerir, ornegin:
#   CHV_dataset/images/ppe_1106.jpg
# Yol, data/ klasorune GORECEDIR (yani data/CHV_dataset/images/... demek).

bolumler = {}
for ad in BOLUM_ADLARI:
    yol = SPLIT_DIR / f"{ad}.txt"
    satirlar = [
        s.strip().replace("\\", "/")   # Windows "\" ayracini "/" yap, tutarlilik icin
        for s in yol.read_text().splitlines()
        if s.strip()                    # bos satirlari ele
    ]
    bolumler[ad] = satirlar
    print(f"{ad:6}: {len(satirlar):5} satir")

print()

# --- 2) AYNI DOSYA BIR BOLUMDE IKI KEZ GECIYOR MU? ---------------------------
# set() ayni elemani bir kez tutar. Liste uzunlugu ile set uzunlugu
# arasindaki fark = yinelenen satir sayisi.

for ad, satirlar in bolumler.items():
    yinelenen = len(satirlar) - len(set(satirlar))
    print(f"{ad:6}: {yinelenen} yinelenen satir")

print()

# --- 3) BOLUNMEDE GECEN DOSYALAR DISKTE VAR MI? ------------------------------
eksik = []
for ad, satirlar in bolumler.items():
    for s in satirlar:
        if not (DATA / s).exists():
            eksik.append((ad, s))

print(f"Bolunmede gecen ama diskte olmayan goruntu: {len(eksik)}")
for e in eksik[:5]:
    print("   ", e)

print()

# --- 4) SIZINTI KONTROLU: KUMELER ARASI CAKISMA ------------------------------
# Python'da kume kesisimi "&" operatoruyle alinir.
# Bu uc kesisim de BOS olmak zorunda.

kumeler = {ad: set(s) for ad, s in bolumler.items()}
sizinti_var = False

for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
    ortak = kumeler[a] & kumeler[b]
    print(f"{a:6} ile {b:6} ortak goruntu: {len(ortak)}")
    if ortak:
        sizinti_var = True
        for o in sorted(ortak)[:5]:
            print("     ", o)

print()

# --- 5) KAPSAMA: TUM GORUNTULER KULLANILIYOR MU? -----------------------------
# union(*...) birden fazla kumeyi birlestirir.
birlesim = set().union(*kumeler.values())

# Diskteki goruntuleri ayni biçimde yazalim ki karsilastirabilelim
diskteki = {f"CHV_dataset/images/{p.name}" for p in GORUNTU_DIR.glob("*.jpg")}

print(f"Bolunmelerdeki benzersiz goruntu : {len(birlesim)}")
print(f"Diskteki toplam goruntu          : {len(diskteki)}")
print(f"Hicbir bolumde yer almayan       : {len(diskteki - birlesim)}")
print(f"Bolunmede var, diskte yok        : {len(birlesim - diskteki)}")

print()

# --- 6) AYNI ICERIKLI GORUNTU VAR MI? (gizli sizinti) ------------------------
# Dosya ADLARI farkli olsa bile ICERIK ayni olabilir. Ornegin ayni fotograf
# veri setine iki kez eklenmis olabilir. Bu da sizintidir ve ad karsilastirmasi
# ile yakalanamaz.
#
# MD5: dosya icerigini 32 karakterlik bir "parmak izine" cevirir.
# Iki dosyanin parmak izi ayniysa icerikleri bayt bayt aynidir.
# (MD5 guvenlik icin zayiftir ama yinelenen dosya bulmak icin fazlasiyla yeterli
#  ve hizlidir; burada guvenlik amacimiz yok.)

def dosya_hash(yol):
    return hashlib.md5(yol.read_bytes()).hexdigest()

# defaultdict(list): yeni bir hash gorunce otomatik bos liste acar,
# "if hash not in sozluk" kontrolu yazmamiza gerek kalmaz.
hash_gruplari = defaultdict(list)
for p in sorted(GORUNTU_DIR.glob("*.jpg")):
    hash_gruplari[dosya_hash(p)].append(p.name)

# Bir hash'te birden fazla dosya varsa, o dosyalar aynidir.
yinelenen_gruplar = [g for g in hash_gruplari.values() if len(g) > 1]

print(f"Ayni icerikli goruntu grubu : {len(yinelenen_gruplar)}")

# Hangi goruntu hangi bolumde? Ters sozluk kuralim.
nereye = {}
for ad, satirlar in bolumler.items():
    for s in satirlar:
        nereye[s.split("/")[-1]] = ad   # "..../ppe_0001.jpg" -> "ppe_0001.jpg"

# Yinelenen gruplardan KAC TANESI farkli bolumlere yayilmis?
# Ayni bolum icinde yinelenme sorun degil (sadece fazlalik),
# FARKLI bolumlere yayilmissa bu GERCEK SIZINTIDIR.
kritik = []
for grup in yinelenen_gruplar:
    bulundugu_bolumler = {nereye.get(ad, "?") for ad in grup}
    if len(bulundugu_bolumler) > 1:
        kritik.append((grup, sorted(bolundugu_bolumler)))

print(f"Bunlardan FARKLI bolumlere yayilan (gercek sizinti): {len(kritik)}")
for grup, bols in kritik[:10]:
    print("   ", grup, "->", bols)

print()
print("=" * 60)
if sizinti_var or kritik:
    print("SONUC: SIZINTI TESPIT EDILDI - egitime baslamadan cozulmeli!")
else:
    print("SONUC: SIZINTI YOK - bolunme guvenli, egitime gecilebilir.")
print("=" * 60)