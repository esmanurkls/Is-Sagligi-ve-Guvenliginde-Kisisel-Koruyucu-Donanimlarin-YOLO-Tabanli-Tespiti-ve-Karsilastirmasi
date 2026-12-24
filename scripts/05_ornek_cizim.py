# =============================================================================
# 05_ornek_cizim.py
# AMAC: Etiket kutularini goruntu uzerine cizerek YOLO format yorumumuzu
#       GORSEL olarak dogrulamak.
#
# NEDEN SART:
#   YOLO'da x_merkez/y_merkez kutunun MERKEZIDIR, sol ust kosesi degil.
#   Bu ikisini karistirmak cok yaygin bir hatadir ve SAYISAL kontrollerle
#   YAKALANMAZ -- degerler hala [0,1] araliginda ve "gecerli" gorunur.
#   Tek dogrulama yolu kutulari cizip gozle bakmaktir.
# =============================================================================

import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches   # dikdortgen cizmek icin

from PIL import Image
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data" / "CHV_dataset"
GORUNTU_DIR = VERI / "images"
ETIKET_DIR = VERI / "annotations"
SEKIL_DIR = KOK / "ciktilar" / "sekiller"
SEKIL_DIR.mkdir(parents=True, exist_ok=True)

SINIFLAR = ["person", "vest", "blue helmet",
            "red helmet", "white helmet", "yellow helmet"]

# Her sinif icin ayri renk. Kask siniflarini kendi renklerine yakin sectim
# ki gorsel kontrol kolay olsun.
RENKLER = ["#FF00FF", "#00FF00", "#0066FF", "#FF0000", "#FFFFFF", "#FFD700"]

# SEED: rastgele secimi TEKRAR URETILEBILIR yapar. Ayni seed ile her
# calistirmada AYNI 6 goruntu secilir. Bilimsel calismada sart -- yoksa
# raporda gosterdigin sekli bir daha uretemezsin.
random.seed(42)

tum_goruntuler = sorted(GORUNTU_DIR.glob("*.jpg"))
secilenler = random.sample(tum_goruntuler, 6)

# 2 satir x 3 sutunluk bir izgara olustur
fig, eksenler = plt.subplots(2, 3, figsize=(16, 9))
eksenler = eksenler.flatten()   # 2x3 matrisi tek boyutlu listeye cevir

for eksen, g in zip(eksenler, secilenler):

    with Image.open(g) as im:
        im = im.convert("RGB")   # bazi jpg'ler gri tonlamali olabilir
        G, Y = im.size
        eksen.imshow(im)          # goruntuyu eksene ciz

    etiket = ETIKET_DIR / (g.stem + ".txt")
    for satir in etiket.read_text().splitlines():
        if not satir.strip():
            continue

        p = satir.split()
        sinif_id = int(p[0])
        x_c, y_c, g_norm, y_norm = map(float, p[1:])

        # --- NORMALIZE MERKEZ -> PIKSEL SOL UST KOSE ---
        # matplotlib'in Rectangle'i SOL UST koseyi ister.
        # YOLO ise MERKEZ verir. Donusum:
        #     sol = merkez_x - genislik/2
        #     ust = merkez_y - yukseklik/2
        # Bu donusumu yanlis yaparsak kutular kayar -- zaten test ettigimiz sey bu.
        g_px = g_norm * G
        y_px = y_norm * Y
        sol = x_c * G - g_px / 2
        ust = y_c * Y - y_px / 2

        kutu = patches.Rectangle(
            (sol, ust), g_px, y_px,
            linewidth=1.8,
            edgecolor=RENKLER[sinif_id],
            facecolor="none",          # ici bos, sadece cerceve
        )
        eksen.add_patch(kutu)

        # Sinif adini kutunun ustune yaz
        eksen.text(sol, ust - 3, SINIFLAR[sinif_id],
                   color=RENKLER[sinif_id], fontsize=7,
                   bbox=dict(facecolor="black", alpha=0.6, pad=1, edgecolor="none"))

    eksen.set_title(g.name, fontsize=9)
    eksen.axis("off")       # eksen cizgilerini ve sayilari gizle

plt.tight_layout()
cikti = SEKIL_DIR / "sekil3_ornek_etiketler.png"
plt.savefig(cikti, dpi=150)
plt.close()

print("Secilen goruntuler:")
for g in secilenler:
    print("   ", g.name)
print(f"\nKaydedildi: {cikti}")