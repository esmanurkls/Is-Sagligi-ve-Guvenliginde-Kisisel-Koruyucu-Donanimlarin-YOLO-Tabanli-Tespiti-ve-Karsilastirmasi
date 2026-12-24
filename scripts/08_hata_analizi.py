# =============================================================================
# 08_hata_analizi.py
# AMAC: Test kumesindeki her gercek kutuyu model tahminleriyle eslestirerek
#       KACIRILAN nesneleri belirlemek ve kacirilan nesnelerin boyutlarini
#       bulunanlarla karsilastirmak.
#
# NEDEN: Karmasiklik matrisi "kacirma var" diyor ama "neden" demiyor. Bu
#        betik, kacirilan nesnelerin ortak ozelligini (boyut) olcuyor.
#
# ON KOSUL: Her iki model icin detect.py tum test kumesinde --save-txt ile
#           calistirilmis olmali:
#   python detect.py --weights ciktilar/egitim/yolov5s_chv/weights/best.pt \
#       --source dataset/images/test --img 640 --conf-thres 0.25 \
#       --save-txt --save-conf --nosave \
#       --project ciktilar/ornek_tespit --name yolov5s_tumtest
#   (yolov5m icin ayni komut, --name yolov5m_tumtest)
#
# CIKTI: ekrana tablo + ciktilar/loglar/09_hata_analizi.txt
# =============================================================================

import statistics as ist
from collections import defaultdict
from pathlib import Path

from PIL import Image

KOK = Path(__file__).resolve().parent.parent
GERCEK = KOK / "dataset" / "labels" / "test"
GORUNTU = KOK / "dataset" / "images" / "test"
TAHMIN = {
    "yolov5s": KOK / "ciktilar" / "ornek_tespit" / "yolov5s_tumtest" / "labels",
    "yolov5m": KOK / "ciktilar" / "ornek_tespit" / "yolov5m_tumtest" / "labels",
}
CIKTI = KOK / "ciktilar" / "loglar" / "09_hata_analizi.txt"

SINIF_ADI = ["person", "vest", "blue helmet",
             "red helmet", "white helmet", "yellow helmet"]

AG_GIRISI = 640          # modellerin fiilen isledigi cozunurluk
KUCUK_ESIK = 32 * 32     # Wu ve ark. esigi: kucuk nesne siniri (piksel kare)
IOU_ESIGI = 0.5          # bir gercek kutunun "bulundu" sayilmasi icin


def kutulari_oku(yol: Path, hedef_sinif: int):
    """Bir YOLO etiket dosyasindan belirli sinifa ait kutulari okur.

    Hem gercek etiket (5 alan) hem tahmin (6 alan, sonuncusu guven) dosyalari
    ayni fonksiyonla okunabilir; ilk bes alan ikisinde de aynidir.
    Donus: (x1, y1, x2, y2, genislik, yukseklik) -- hepsi normalize.
    """
    if not yol.exists():
        return []
    kutular = []
    for satir in yol.read_text().split("\n"):
        alan = satir.split()
        if len(alan) >= 5 and int(alan[0]) == hedef_sinif:
            mx, my, gen, yuk = (float(x) for x in alan[1:5])
            kutular.append((mx - gen / 2, my - yuk / 2,
                            mx + gen / 2, my + yuk / 2, gen, yuk))
    return kutular


def ortusme(a, b) -> float:
    """Iki kutunun IoU (kesisim bolu birlesim) degerini hesaplar."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    kesisim = (x2 - x1) * (y2 - y1)
    alan_a = (a[2] - a[0]) * (a[3] - a[1])
    alan_b = (b[2] - b[0]) * (b[3] - b[1])
    return kesisim / (alan_a + alan_b - kesisim)


def cozumle():
    """Her sinif ve model icin bulunan/kacirilan nesne boyutlarini hesaplar."""
    sonuc = {}
    kucuk_sayaci = defaultdict(lambda: [0, 0])   # sinif -> [kucuk, toplam]

    for sinif in range(6):
        for model, tahmin_dizini in TAHMIN.items():
            bulunan, kacirilan = [], []

            for etiket in sorted(GERCEK.glob("*.txt")):
                gercek_kutular = kutulari_oku(etiket, sinif)
                if not gercek_kutular:
                    continue

                W, H = Image.open(GORUNTU / f"{etiket.stem}.jpg").size
                # Letterbox: uzun kenar 640'a olceklenir, en-boy orani korunur
                olcek = AG_GIRISI / max(W, H)
                tahmin_kutular = kutulari_oku(tahmin_dizini / etiket.name, sinif)

                for k in gercek_kutular:
                    # Nesnenin AG GIRISINDEKI piksel alani
                    piksel_alan = (k[4] * W * olcek) * (k[5] * H * olcek)

                    # Ilk modelde sinif bazli kucuk nesne sayimini da yap
                    if model == "yolov5s":
                        kucuk_sayaci[sinif][1] += 1
                        if piksel_alan < KUCUK_ESIK:
                            kucuk_sayaci[sinif][0] += 1

                    eslesti = any(ortusme(k, t) >= IOU_ESIGI
                                  for t in tahmin_kutular)
                    (bulunan if eslesti else kacirilan).append(piksel_alan)

            sonuc[(sinif, model)] = (bulunan, kacirilan)

    return sonuc, kucuk_sayaci


if __name__ == "__main__":
    sonuc, kucuk_sayaci = cozumle()
    satirlar = []

    satirlar.append("BULUNAN VE KACIRILAN NESNELERIN MEDYAN ALANI "
                    f"({AG_GIRISI} olceginde, piksel kare)")
    satirlar.append(f"{'sinif':<15}{'model':<9}{'bulunan':>8}{'medyan':>9}"
                    f"{'kacan':>7}{'medyan':>9}{'oran':>7}")
    satirlar.append("-" * 64)
    for sinif in range(6):
        for model in TAHMIN:
            bulunan, kacirilan = sonuc[(sinif, model)]
            if not bulunan and not kacirilan:
                continue
            mb = ist.median(bulunan) if bulunan else 0
            mk = ist.median(kacirilan) if kacirilan else 0
            oran = f"{mb / mk:.1f}x" if mk else "-"
            satirlar.append(f"{SINIF_ADI[sinif]:<15}{model:<9}{len(bulunan):>8}"
                            f"{mb:>9.0f}{len(kacirilan):>7}{mk:>9.0f}{oran:>7}")

    satirlar.append("")
    satirlar.append("TEST KUMESINDE KUCUK NESNE ORANI VE KACIRMA ORANI")
    satirlar.append(f"{'sinif':<15}{'kucuk/toplam':>14}{'kucuk%':>8}"
                    f"{'kacirma% s':>12}{'kacirma% m':>12}")
    satirlar.append("-" * 61)
    for sinif in range(6):
        kucuk, toplam = kucuk_sayaci[sinif]
        if not toplam:
            continue
        oranlar = []
        for model in ("yolov5s", "yolov5m"):
            bulunan, kacirilan = sonuc[(sinif, model)]
            n = len(bulunan) + len(kacirilan)
            oranlar.append(100 * len(kacirilan) / n if n else 0)
        satirlar.append(f"{SINIF_ADI[sinif]:<15}{f'{kucuk}/{toplam}':>14}"
                        f"{100 * kucuk / toplam:>7.1f}%"
                        f"{oranlar[0]:>11.1f}%{oranlar[1]:>11.1f}%")

    metin = "\n".join(satirlar)
    print(metin)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    CIKTI.write_text(metin + "\n", encoding="utf-8")
    print(f"\nKaydedildi: {CIKTI}")
