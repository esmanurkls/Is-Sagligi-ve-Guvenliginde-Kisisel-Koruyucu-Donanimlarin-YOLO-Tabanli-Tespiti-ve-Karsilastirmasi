# -*- coding: utf-8 -*-
"""
10_teslim_paketi.py
-------------------
Teslim edilecek 220229011.zip dosyasini olusturur.

Pakete GIREN:   rapor (docx + pdf), kaynak kod, egitilmis agirliklar (best.pt),
                degerlendirme ciktilari, sekiller, loglar.
Pakete GIRMEYEN: veri seti (ucuncu tarafa ait, kamuya acik), YOLOv5 klonu
                (surum README'de commit ile bildiriliyor), kaynak makale PDF'i
                (telifli), deneme/duman testi kosulari, last.pt dosyalari,
                sanal ortam.

BOYUT SINIRI
------------
Teslim sistemi en fazla 100 MB'lik dosya kabul ediyor. Paketi bu sinirin
altinda tutmak icin uc onlem alindi:
  1. Ikinci tohum (seed 1) kosularinin best.pt agirliklari pakete alinmiyor.
     Bu kosularin egitim kayitlari, egrileri ve test olcumleri pakette;
     yalnizca agirlik dosyalari disarida (scripts/egitim_seed1.ps1 ile ayni
     tohum degeriyle yeniden uretilebilir).
  2. Karsilastirma videosu ve train_batch*.jpg mozaik ornekleri alinmiyor.
  3. Kalan gorseller ZIP'e yazilirken yeniden sikistiriliyor. Bu islem
     BELLEKTE yapilir; diskteki ozgun gorseller hicbir sekilde degismez.

Calistirma:
  .venv\\Scripts\\python.exe scripts\\10_teslim_paketi.py
"""

import io
import os
import sys
import zipfile

from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIKTI = os.path.join(KOK, "220229011.zip")

# ZIP'e yazilirken gorsellere uygulanacak JPEG kalite degeri.
# 72, gozle fark edilir bozulma olusturmadan yaklasik %30 yer kazandiriyor.
JPEG_KALITE = 72

# Pakete girecek tekil dosyalar
DOSYALAR = [
    "README.md",
    "requirements.txt",
    "chv_local.yaml",
    "rapor/220229011_rapor.docx",
    "rapor/220229011_rapor.pdf",
]

# Pakete girecek klasorler
KLASORLER = [
    "scripts",
    "ciktilar/degerlendirme",
    "ciktilar/sekiller",
    "ciktilar/ornek_tespit",
    "ciktilar/loglar",
]

# Yalnizca bu egitim kosulari (deneme kosulari disarida)
EGITIM_KOSULARI = [
    "yolov5s_chv",
    "yolov5m_chv",
    "yolov5s_chv_seed1",
    "yolov5m_chv_seed1",
]


# Kisisel sunum hazirlik belgesi ve onu ureten betik teslime girmez:
# bu belge hocaya sunulacak rapor degil, ogrencinin kendi calisma notudur.
KISISEL = {
    "scripts/11_calisma_pdf.py",
    "scripts/13_aciklamali_rapor.py",
    "rapor/calisma_dokumani.md",
    "rapor/220229011_calisma_notlari.docx",
    "rapor/aciklamalar.md",
    "rapor/220229011_aciklamali_rapor.docx",
    "rapor/_aciklamasiz_ogeler.txt",
    "scripts/14_kisa_rapor.py",
    "rapor/rapor_kisa.md",
    "rapor/220229011_rapor_kisa.docx",
    "rapor/220229011_rapor_kisa.pdf",
    "scripts/15_sunum_kiti.py",
    "rapor/sunum_kiti.md",
    "rapor/220229011_sunum_kiti.docx",
    "rapor/220229011_sunum_kiti.pdf",
    # Raporun markdown kaynagi: icerigi zaten .docx ve .pdf olarak pakette.
    # Calisma notlari ve taslak isaretleri tasidigi icin pakete alinmiyor.
    "rapor/rapor_taslak.md",
}


def atlanir(yol):
    """Pakete alinmayacak dosyalari belirler."""
    ad = os.path.basename(yol)
    if yol in KISISEL:
        return True
    if ad == "last.pt":          # yalnizca best.pt teslim edilir
        return True
    if ad.endswith(".pyc") or "__pycache__" in yol:
        return True

    # --- 100 MB sinirini tutturmak icin birakilanlar ---
    # Ikinci tohum kosularinin agirliklari: bu kosularin butun olcumleri
    # ve egrileri pakette kaliyor, yalnizca 49.6 MB'lik agirlik dosyalari
    # disarida. Ilk tohumun (seed 0) iki agirligi pakette.
    if ad == "best.pt" and "_seed1" in yol:
        return True
    # Karsilastirma videosu: hocanin istedigi teslim kalemleri arasinda yok.
    if ad.endswith(".mp4"):
        return True
    # YOLOv5'in urettigi egitim mozaigi ornekleri: veri setinin gorunumunu
    # gosteriyorlar, veri seti zaten pakete girmiyor.
    if ad.startswith("train_batch"):
        return True
    return False


def gorsel_sikistir(tam_yol, uzanti):
    """Gorseli bellekte yeniden sikistirip bayt dizisi olarak dondurur.

    Diskteki dosyaya dokunulmaz; yalnizca ZIP'e yazilacak kopya kucultulur.
    Kazanc yoksa None doner ve dosya oldugu gibi paketlenir.
    """
    try:
        im = Image.open(tam_yol)
        # Saydam zemin varsa beyaza yapistir, yoksa siyah cikar.
        if im.mode in ("RGBA", "LA"):
            arka = Image.new("RGB", im.size, (255, 255, 255))
            arka.paste(im, mask=im.split()[-1])
            im = arka
        else:
            im = im.convert("RGB")

        tampon = io.BytesIO()
        if uzanti == ".jpg":
            im.save(tampon, "JPEG", quality=JPEG_KALITE, optimize=True)
        else:
            # Grafik ve matris gorselleri az renk icerir; 256 renkli palet
            # dosyayi kucultur, cizgiler ve yazilar okunakli kalir.
            palet = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
            palet.save(tampon, "PNG", optimize=True)

        veri = tampon.getvalue()
        if len(veri) >= os.path.getsize(tam_yol):
            return None      # kucultme ise yaramadi, ozgun dosyayi kullan
        return veri
    except Exception as hata:
        print(f"  UYARI: {tam_yol} sikistirilamadi ({hata}), ozgun hali kondu")
        return None


def klasor_ekle(z, goreli_kok, sayac):
    tam = os.path.join(KOK, goreli_kok)
    for dizin, _, dosyalar in os.walk(tam):
        for d in dosyalar:
            tam_yol = os.path.join(dizin, d)
            goreli = os.path.relpath(tam_yol, KOK).replace("\\", "/")
            if atlanir(goreli):
                continue

            uzanti = os.path.splitext(d)[1].lower()
            veri = None
            if uzanti in (".jpg", ".jpeg", ".png"):
                veri = gorsel_sikistir(tam_yol, ".jpg" if uzanti != ".png" else ".png")

            if veri is None:
                z.write(tam_yol, goreli)
                sayac[1] += os.path.getsize(tam_yol)
            else:
                z.writestr(goreli, veri)
                sayac[1] += len(veri)
                sayac[2] += 1
            sayac[0] += 1


def main():
    if os.path.exists(CIKTI):
        os.remove(CIKTI)

    sayac = [0, 0, 0]  # [dosya adedi, ham bayt, sikistirilan gorsel adedi]
    with zipfile.ZipFile(CIKTI, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d in DOSYALAR:
            tam = os.path.join(KOK, d)
            if not os.path.exists(tam):
                raise SystemExit(f"EKSIK DOSYA: {d}")
            z.write(tam, d)
            sayac[0] += 1
            sayac[1] += os.path.getsize(tam)

        for k in KLASORLER:
            klasor_ekle(z, k, sayac)

        for kosu in EGITIM_KOSULARI:
            yol = f"ciktilar/egitim/{kosu}"
            if not os.path.isdir(os.path.join(KOK, yol)):
                raise SystemExit(f"EKSIK KOSU: {yol}")
            klasor_ekle(z, yol, sayac)

    sikistirilmis = os.path.getsize(CIKTI)
    print(f"Olusturuldu : {CIKTI}")
    print(f"  dosya     : {sayac[0]}")
    print(f"  ham boyut : {sayac[1] / 1024 / 1024:.1f} MB")
    print(f"  zip boyut : {sikistirilmis / 1024 / 1024:.1f} MB")
    print(f"  sikisma   : %{100 * (1 - sikistirilmis / sayac[1]):.0f}")
    print(f"  kucultulen gorsel : {sayac[2]}")

    # Teslim sisteminin siniri: 100 MB. Asilirsa paket yuklenemez.
    sinir = 100 * 1024 * 1024
    if sikistirilmis >= sinir:
        print(f"  DURUM     : SINIR ASILDI ({sikistirilmis / 1024 / 1024:.1f} MB >= 100 MB)")
    else:
        pay = (sinir - sikistirilmis) / 1024 / 1024
        print(f"  DURUM     : 100 MB sinirinin altinda, {pay:.1f} MB pay var")


if __name__ == "__main__":
    main()
