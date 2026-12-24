# -*- coding: utf-8 -*-
"""
09_word_olustur.py
------------------
rapor/rapor_taslak.md dosyasini hocanin verdigi SIU/IEEE Word sablonuna
(rapor/proje formati (1).docx) aktarir ve sekilleri gomerek
rapor/220229011_rapor.docx dosyasini uretir.

Neden sablondan uretiyoruz?
  Sablon yalnizca bicim degil, otomatik numaralandirma tanimlarini da
  tasiyor. Belgeyi sablonu acip icerigini bosaltarak kurdugumuz icin
  "Heading 1" -> I., II., ...   "Heading 2" -> A., B., ...
  "table head" -> TABLO I., TABLO II., ...   "figure caption" -> Sekil. 1.
  numaralari Word tarafindan otomatik veriliyor. Bu sayede elle numara
  yazmiyoruz ve numaralar asla kaymiyor.

Calistirma:
  .venv\\Scripts\\python.exe scripts\\09_word_olustur.py
"""

import re
import sys
import glob
import os
import copy

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

sys.stdout.reconfigure(encoding="utf-8")

# ----------------------------------------------------------------------
# YOLLAR
# ----------------------------------------------------------------------
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SABLON = glob.glob(os.path.join(KOK, "rapor", "proje*.docx"))[0]
TASLAK = os.path.join(KOK, "rapor", "rapor_taslak.md")
CIKTI = os.path.join(KOK, "rapor", "220229011_rapor.docx")
SEKIL_KLASORU = os.path.join(KOK, "ciktilar", "sekiller")

# Kapakta yer alacak yazar kunyesi (IEEE duzeni: ad, kurum, kimlik, e-posta)
YAZAR = "Esma Nur Keleşoğlu"
KURUM = "Kocaeli Üniversitesi, Yazılım Mühendisliği Bölümü"
OGRENCI_NO = "220229011"
EPOSTA = "esmanurkelesoglu7@gmail.com"

# Iki sutunlu duzende bir sutunun genisligi (inc).
# A4 = 8.27", sol/sag kenar bosluk 0.51", sutun arasi bosluk 0.25"
SUTUN_GENISLIK = 3.40
TAM_GENISLIK = 7.00          # iki sutunu birden kaplayan ogeler icin
TABLO_TAM_ESIK = 5           # bu kadar VEYA daha fazla sutunu olan tablo tam genislige gider

# Sutun sayisi esigin altinda olsa da tam genislige alinacak tablolar.
# (Satir etiketleri uzun oldugundan dar sutunda satir ortasindan boluniyorlar.)
TABLO_TAM_ZORLA = [
    "ÇIKARIM HIZI VE MODEL BOYUTU",
]

# ----------------------------------------------------------------------
# SEKIL YAPILANDIRMASI
#   Konum taslaktaki "**SEKIL N.**" satirindan gelir; icerik buradan.
#   genislik: her goruntunun inc cinsinden genisligi
#   yanyana : True ise goruntuler ayni paragrafta yan yana dizilir
#   tam     : True ise sekil iki sutunu birden kaplar
# ----------------------------------------------------------------------
SEKILLER = {
    1: dict(tam=False, yanyana=False, genislik=SUTUN_GENISLIK,
            dosyalar=["sekil1_sinif_dagilimi.png"],
            baslik="Veri setindeki sınıfların nesne sayısına göre dağılımı."),
    2: dict(tam=False, yanyana=False, genislik=SUTUN_GENISLIK,
            dosyalar=["sekil2_boyut_dagilimi.png"],
            baslik="Sınıf bazında nesne boyut dağılımı (640 x 640 giriş ölçeğinde)."),
    3: dict(tam=True, yanyana=False, genislik=TAM_GENISLIK,
            dosyalar=["sekil3_ornek_etiketler.png"],
            baslik="Veri setinden rastgele seçilen görüntüler üzerine çizilmiş "
                   "etiket kutuları. Kutu renkleri sınıf kimliğine göre atanmıştır."),
    4: dict(tam=True, yanyana=False, genislik=TAM_GENISLIK,
            dosyalar=["sekil4a_egitim_egrileri_yolov5s.png",
                      "sekil4b_egitim_egrileri_yolov5m.png"],
            baslik="Eğitim ve doğrulama eğrileri. (a) YOLOv5s, (b) YOLOv5m. "
                   "Her panelde soldan sağa kutu, nesnelik ve sınıf kayıpları ile "
                   "kesinlik, duyarlılık ve mAP değerleri yer almaktadır."),
    5: dict(tam=True, yanyana=True, genislik=3.45,
            dosyalar=["sekil5a_karmasiklik_matrisi_yolov5s.png",
                      "sekil5b_karmasiklik_matrisi_yolov5m.png"],
            baslik="Test kümesi karmaşıklık matrisleri. (a) YOLOv5s, (b) YOLOv5m. "
                   "Sütunlar gerçek sınıfı, satırlar model tahminini göstermektedir."),
    6: dict(tam=True, yanyana=True, genislik=3.45,
            dosyalar=["sekil6a_pr_egrisi_yolov5s.png",
                      "sekil6b_pr_egrisi_yolov5m.png"],
            baslik="Test kümesi kesinlik-duyarlılık eğrileri. "
                   "(a) YOLOv5s, (b) YOLOv5m."),
    7: dict(tam=True, yanyana=False, genislik=5.30,
            dosyalar=["sekil7_ornek_tespitler.png"],
            baslik="Örnek tespit sonuçları. Her satırda sırasıyla (a) gerçek etiket, "
                   "(b) YOLOv5s tahmini, (c) YOLOv5m tahmini yer almaktadır."),
    8: dict(tam=True, yanyana=False, genislik=4.90,
            dosyalar=["sekil8_blue_helmet_kacirma.png"],
            baslik="`blue helmet` sınıfındaki iki farklı hata türü. Üst satır: her iki "
                   "modelin de kaçırdığı mavi kask. Alt satır: sarı kask olarak "
                   "yanlış sınıflandırılan mavi kask."),
    9: dict(tam=True, yanyana=False, genislik=TAM_GENISLIK,
            dosyalar=["sekil9_blue_helmet_basarili.png"],
            baslik="`blue helmet` sınıfının her iki modelce de başarıyla tespit "
                   "edildiği örnek."),
}

# ----------------------------------------------------------------------
# YARDIMCI ISLEVLER
# ----------------------------------------------------------------------

def sutun_ayarla(bolum, adet, bosluk_twip=360):
    """Bir bolumun kac sutuna bolunecegini ayarlar (1 = tam genislik)."""
    sectPr = bolum._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(adet))
    cols.set(qn("w:space"), str(bosluk_twip))
    cols.set(qn("w:equalWidth"), "1")
    # Onceden tanimlanmis tekil sutun genislikleri varsa temizle
    for c in list(cols.findall(qn("w:col"))):
        cols.remove(c)


def numara_boslugu_duzelt(belge):
    """Sekil basligi numarasi ile metni arasina bosluk koyar.

    Sablondaki numaralandirma tanimi son ek (w:suff) belirtmedigi icin Word
    varsayilan olarak sekmeyi kullaniyor; ortalanmis paragrafta sekme
    kayboldugundan "Sekil. 1.Metin" gibi bitisik bir cikti olusuyor.
    Son eki acikca "space" yapiyoruz. w:suff, semada w:lvlText'ten ONCE
    gelmek zorunda oldugu icin oraya yerlestiriyoruz.
    """
    try:
        num = belge.part.numbering_part.element
    except (AttributeError, KeyError):
        return 0
    sayac = 0
    for an in num.findall(qn("w:abstractNum")):
        for lvl in an.findall(qn("w:lvl")):
            ps = lvl.find(qn("w:pStyle"))
            if ps is None or ps.get(qn("w:val")) != "figurecaption":
                continue
            lvl_text = lvl.find(qn("w:lvlText"))
            if lvl_text is None:
                continue
            suff = lvl.find(qn("w:suff"))
            if suff is None:
                suff = OxmlElement("w:suff")
                lvl_text.addprevious(suff)
            suff.set(qn("w:val"), "space")
            sayac += 1
    return sayac


def belge_ozellikleri(belge, baslik):
    """Word dosya ozelliklerini (metadata) duzeltir.

    Belgeyi sablondan uretiyoruz; sablonun kendi ozellikleri de beraberinde
    geliyor. Duzeltilmezse dosyaya sag tiklayip ozelliklere bakan biri
    sunlari gorur:
        Yazar  : IEEE
        Baslik : "Paper Title (use style: paper title)"
        Son kaydeden : sablonu hazirlayan kisinin adi
    Bunlar belgenin icerigiyle ilgisizdir ve sablonun doldurulup
    temizlenmedigi izlenimi verir. Bu yuzden acikca yaziyoruz.
    """
    o = belge.core_properties
    o.author = YAZAR
    o.last_modified_by = YAZAR
    o.title = baslik
    o.subject = "Nesne tespiti ile kisisel koruyucu donanim denetimi"
    o.keywords = ("nesne tespiti; YOLOv5; kisisel koruyucu donanim; "
                  "is sagligi ve guvenligi; derin ogrenme; transfer ogrenme")
    o.category = ""
    o.comments = ""


def govdeyi_bosalt(belge):
    """Sablonun ornek icerigini siler; son sectPr (sayfa duzeni) korunur."""
    govde = belge.element.body
    for cocuk in list(govde):
        if cocuk.tag == qn("w:sectPr"):
            continue
        govde.remove(cocuk)


# Satir ici bicimlendirme: **kalin**, *egik*, `kod` (kod -> egik)
PARCA = re.compile(r"(\*\*.+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`)", re.S)


def metin_ekle(p, metin, kalin=False, italik=False):
    """Markdown satir ici bicimlendirmesini Word run'larina cevirir.

    Ic ice bicimleri de destekler: **`sinif adi` ile karsilastirma** gibi
    kalin icinde gecen `kod` isaretleri de dogru islenir. Bunun icin islev
    kendini yinelemeli olarak cagirir.
    """
    for parca in PARCA.split(metin):
        if not parca:
            continue
        if parca.startswith("**") and parca.endswith("**") and len(parca) > 4:
            metin_ekle(p, parca[2:-2], True, italik)
        elif parca.startswith("`") and parca.endswith("`") and len(parca) > 2:
            # Sinif adlari ve dosya yollari egik yazilir (IEEE alisilmis kullanim)
            metin_ekle(p, parca[1:-1], kalin, True)
        elif parca.startswith("*") and parca.endswith("*") and len(parca) > 2:
            metin_ekle(p, parca[1:-1], kalin, True)
        else:
            r = p.add_run(parca)
            if kalin:
                r.bold = True
            if italik:
                r.italic = True
    return p


def kenarlik_ver(hucre, ust=0, alt=0):
    """Hucreye yalnizca yatay cizgi verir (IEEE tablolarinda dikey cizgi yoktur)."""
    tcPr = hucre._tc.get_or_add_tcPr()
    eski = tcPr.find(qn("w:tcBorders"))
    if eski is not None:
        tcPr.remove(eski)
    b = OxmlElement("w:tcBorders")
    for ad, kalinlik in (("top", ust), ("bottom", alt)):
        el = OxmlElement("w:" + ad)
        if kalinlik:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(kalinlik))
            el.set(qn("w:color"), "000000")
        else:
            el.set(qn("w:val"), "nil")
        el.set(qn("w:space"), "0")
        b.append(el)
    tcPr.append(b)


def hucre_bosluk_ayarla(tablo):
    """Hucre ic bosluklarini daraltir; 8 punto tabloda satir yuksekligini dusurur."""
    tblPr = tablo._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for ad, deger in (("top", 20), ("bottom", 20), ("left", 60), ("right", 60)):
        el = OxmlElement("w:" + ad)
        el.set(qn("w:w"), str(deger))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def sekil_ekle(belge, no, iki_sutuna_don):
    """Yapilandirmadaki sekli belgeye gomer, altina otomatik numarali baslik koyar.

    iki_sutuna_don: sekil tam genislikteyse, bitince 2 sutuna donmek icin
                    cagrilacak islev.
    """
    yap = SEKILLER[no]
    if yap["yanyana"]:
        p = belge.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for sira, ad in enumerate(yap["dosyalar"]):
            if sira:
                p.add_run("  ")
            p.add_run().add_picture(os.path.join(SEKIL_KLASORU, ad),
                                    width=Inches(yap["genislik"]))
    else:
        for ad in yap["dosyalar"]:
            p = belge.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.add_run().add_picture(os.path.join(SEKIL_KLASORU, ad),
                                    width=Inches(yap["genislik"]))

    # Baslik: "Sekil. N." onekini Word otomatik ekler, biz yalnizca metni yaziyoruz
    bp = belge.add_paragraph(style="figure caption")
    metin_ekle(bp, yap["baslik"])
    return bp


def tablo_ekle(belge, basliklar, satirlar, tam_genislik):
    """Markdown tablosunu IEEE bicimli (yalnizca yatay cizgili) Word tablosuna cevirir."""
    sutun = len(basliklar)
    t = belge.add_table(rows=1 + len(satirlar), cols=sutun)
    t.style = belge.styles["Normal Table"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    hucre_bosluk_ayarla(t)

    # Baslik satiri
    for j, baslik in enumerate(basliklar):
        h = t.cell(0, j)
        h.text = ""
        p = h.paragraphs[0]
        p.style = belge.styles["table col head"]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        metin_ekle(p, baslik)
        for r in p.runs:
            r.bold = True
        kenarlik_ver(h, ust=12, alt=6)

    # Tablo sutuna sigmazsa ikiye bolunup basligini yinelemesin; butunuyle
    # sonraki sutuna gecsin. (Son satir disindaki her satir "sonraki ile
    # birlikte kalsin" olarak isaretlenir.)
    for r in t.rows[:-1]:
        for h in r.cells:
            for par in h.paragraphs:
                par.paragraph_format.keep_with_next = True

    # Hicbir satir sutun ya da sayfa arasinda ikiye bolunmesin
    for r in t.rows:
        trPr = r._tr.get_or_add_trPr()
        bolunme = OxmlElement("w:cantSplit")
        bolunme.set(qn("w:val"), "true")
        trPr.append(bolunme)

    # Tablo sayfaya sigmazsa baslik satiri sonraki sayfada da yinelensin
    trPr = t.rows[0]._tr.get_or_add_trPr()
    tekrar = OxmlElement("w:tblHeader")
    tekrar.set(qn("w:val"), "true")
    trPr.append(tekrar)

    # Veri satirlari
    for i, satir in enumerate(satirlar, start=1):
        son = (i == len(satirlar))
        for j in range(sutun):
            h = t.cell(i, j)
            h.text = ""
            p = h.paragraphs[0]
            p.style = belge.styles["table copy"]
            # Ilk sutun sola, sayisal sutunlar ortaya hizalanir
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0
                           else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            metin_ekle(p, satir[j] if j < len(satir) else "")
            kenarlik_ver(h, ust=0, alt=(12 if son else 0))
    return t


def md_tablo_ayristir(satirlar, i):
    """i. satirdan baslayan markdown tablosunu okur. (basliklar, satirlar, yeni_i)"""
    def boL(s):
        s = s.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [h.strip() for h in s.split("|")]

    basliklar = boL(satirlar[i])
    i += 1
    # Ayirac satiri (|---|---|)
    if i < len(satirlar) and re.match(r"^\s*\|[\s\-:|]+\|\s*$", satirlar[i]):
        i += 1
    veri = []
    while i < len(satirlar) and satirlar[i].lstrip().startswith("|"):
        veri.append(boL(satirlar[i]))
        i += 1
    return basliklar, veri, i


def bos_atla(satirlar, i):
    """Bastaki bos satirlari atlar. (Baslik/Ozetce gibi basliklardan sonra
    gelen bos satir yuzunden paragrafin bos okunmasini onler.)"""
    while i < len(satirlar) and not satirlar[i].strip():
        i += 1
    return i


# Yeni bir liste ogesi baslatan satir: "1. ", "- ", "* "
LISTE_BASI = re.compile(r"^\s*(?:\d+\.|[-*])\s")


def paragraf_topla(satirlar, i):
    """Bos satira kadar olan satirlari tek paragraf olarak birlestirir.

    Araya bos satir konmamis numarali/maddeli liste ogeleri birbirine
    yapismasin diye, ilk satirdan sonra yeni bir liste isareti gorulurse
    paragraf orada biter.
    """
    parcalar = []
    ilk = True
    while i < len(satirlar) and satirlar[i].strip():
        if not ilk and LISTE_BASI.match(satirlar[i]):
            break
        parcalar.append(satirlar[i].strip())
        i += 1
        ilk = False
    return " ".join(parcalar), i


# ----------------------------------------------------------------------
# ANA DONUSTURUCU
# ----------------------------------------------------------------------

def donustur():
    belge = Document(SABLON)
    govdeyi_bosalt(belge)
    numara_boslugu_duzelt(belge)

    # Baslik bolgesi tek sutun olur (IEEE duzeni)
    sutun_ayarla(belge.sections[0], 1)
    durum = {"sutun": 1, "kullanilan_sekiller": set()}

    def tam_genislige_gec():
        if durum["sutun"] == 1:
            return
        b = belge.add_section(WD_SECTION.CONTINUOUS)
        sutun_ayarla(b, 1)
        durum["sutun"] = 1

    def iki_sutuna_gec():
        if durum["sutun"] == 2:
            return
        b = belge.add_section(WD_SECTION.CONTINUOUS)
        sutun_ayarla(b, 2)
        durum["sutun"] = 2

    ham = open(TASLAK, encoding="utf-8").read()
    satirlar = ham.split("\n")
    i = 0
    kaynak_modu = False

    while i < len(satirlar):
        s = satirlar[i]
        duz = s.strip()

        # --- atlanacaklar: bos satir, yatay cizgi, alinti (calisma notlari) ---
        if not duz or re.match(r"^-{3,}$", duz) or duz.startswith(">"):
            i += 1
            continue

        # --- taslak basligi: teslime girmez ---
        if duz.startswith("# RAPOR TASLAĞI"):
            i += 1
            continue

        # --- EK bolumu calisma notudur, teslime girmez ---
        if duz.startswith("## EK"):
            break

        # --- Baslik ---
        if duz == "## Başlık":
            i = bos_atla(satirlar, i + 1)
            baslik, i = paragraf_topla(satirlar, i)
            belge_ozellikleri(belge, baslik)
            p = belge.add_paragraph(style="paper title")
            p.add_run(baslik)
            # Yazar ve kunye alanlari (sablonun 'Author'/'Affiliation' stilleri)
            ya = belge.add_paragraph(style="Author")
            ya.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ya.add_run(YAZAR)
            for satir in (KURUM, OGRENCI_NO, EPOSTA):
                ab = belge.add_paragraph(style="Affiliation")
                ab.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ab.add_run(satir)
            continue

        # --- Ozetce ---
        if duz == "## Özetçe":
            iki_sutuna_gec()
            i = bos_atla(satirlar, i + 1)
            ozet, i = paragraf_topla(satirlar, i)
            p = belge.add_paragraph(style="Abstract")
            metin_ekle(p, "Özetçe—" + ozet)
            continue

        # --- Anahtar kelimeler ---
        if duz == "## Anahtar Kelimeler":
            i = bos_atla(satirlar, i + 1)
            ak, i = paragraf_topla(satirlar, i)
            p = belge.add_paragraph(style="key words")
            metin_ekle(p, "Anahtar Kelimeler—" + ak)
            continue

        # --- Birinci duzey baslik ---
        if duz.startswith("# "):
            iki_sutuna_gec()
            govde = duz[2:].strip()
            if govde.upper().startswith("KAYNAKLAR"):
                p = belge.add_paragraph(style="Heading 5")
                p.add_run("Kaynaklar")
                kaynak_modu = True
            else:
                # "I. GIRIS" -> numarayi Word otomatik verir, biz atiyoruz
                m = re.match(r"^[IVXLC]+\.\s+(.*)$", govde)
                p = belge.add_paragraph(style="Heading 1")
                p.add_run(m.group(1) if m else govde)
            i += 1
            continue

        # --- Ikinci duzey baslik ---
        if duz.startswith("## "):
            iki_sutuna_gec()
            govde = duz[3:].strip()
            # "A. CHV Veri Seti" -> harfi Word otomatik verir
            m = re.match(r"^[A-ZÇĞİÖŞÜ]\.\s+(.*)$", govde)
            p = belge.add_paragraph(style="Heading 2")
            p.add_run(m.group(1) if m else govde)
            i += 1
            continue

        # --- Sekil ---
        m = re.match(r"^\*\*ŞEKİL\s+(\d+)\.\*\*", duz)
        if m:
            no = int(m.group(1))
            if no not in SEKILLER:
                raise SystemExit(f"Sekil {no} icin yapilandirma yok")
            # Sekil blogunun tamamini atla (bos satira kadar)
            while i < len(satirlar) and satirlar[i].strip():
                i += 1
            yap = SEKILLER[no]
            if yap["tam"]:
                tam_genislige_gec()
            else:
                iki_sutuna_gec()
            sekil_ekle(belge, no, iki_sutuna_gec)
            durum["kullanilan_sekiller"].add(no)
            if yap["tam"]:
                iki_sutuna_gec()
            continue

        # --- Tablo basligi (bir veya iki satira yayilabilir) ---
        if duz.startswith("**TABLO"):
            blok = duz
            while not blok.rstrip().endswith("**"):
                i += 1
                blok += " " + satirlar[i].strip()
            i += 1
            icerik = blok.strip()[2:-2].strip()
            # "TABLO XII. BASLIK" -> numarayi Word otomatik verir
            m = re.match(r"^TABLO\s+[IVXLC]+\.\s*(.*)$", icerik, re.S)
            baslik_metni = m.group(1).strip() if m else icerik

            # Sonraki tabloyu bul ve sutun sayisina gore genislige karar ver
            j = i
            while j < len(satirlar) and not satirlar[j].lstrip().startswith("|"):
                j += 1
            basliklar, veri, yeni_i = md_tablo_ayristir(satirlar, j)
            tam = (len(basliklar) >= TABLO_TAM_ESIK
                   or any(z in baslik_metni.upper() for z in TABLO_TAM_ZORLA))

            if tam:
                tam_genislige_gec()
            else:
                iki_sutuna_gec()

            bp = belge.add_paragraph(style="table head")
            bp.paragraph_format.keep_with_next = True
            metin_ekle(bp, baslik_metni)
            tablo_ekle(belge, basliklar, veri, tam)
            # Tablodan sonra bir bosluk paragrafi (Word'de tablo-metin yapismasini onler)
            bos = belge.add_paragraph()
            bos.paragraph_format.space_after = Pt(4)
            if tam:
                iki_sutuna_gec()
            i = yeni_i
            continue

        # --- Basibos tablo (baslik olmadan) ---
        if duz.startswith("|"):
            basliklar, veri, i = md_tablo_ayristir(satirlar, i)
            if len(basliklar) >= TABLO_TAM_ESIK:
                tam_genislige_gec()
                tablo_ekle(belge, basliklar, veri, True)
                iki_sutuna_gec()
            else:
                tablo_ekle(belge, basliklar, veri, False)
            continue

        # --- Kaynakca girdisi ---
        if kaynak_modu and re.match(r"^\[\d+\]", duz):
            govde, i = paragraf_topla(satirlar, i)
            p = belge.add_paragraph(style="Reference")
            metin_ekle(p, govde)
            continue

        # --- Madde isaretli liste ---
        if duz.startswith("- "):
            govde, i = paragraf_topla(satirlar, i)
            p = belge.add_paragraph(style="bullet list")
            metin_ekle(p, govde[2:].strip())
            continue

        # --- Duz paragraf (numarali liste ogeleri dahil; numara korunur) ---
        govde, i = paragraf_topla(satirlar, i)
        p = belge.add_paragraph(style="Body Text")
        metin_ekle(p, govde)

    # Belge iki sutunla bitsin
    iki_sutuna_gec()

    eksik = set(SEKILLER) - durum["kullanilan_sekiller"]
    if eksik:
        print(f"UYARI: su sekiller yerlestirilmedi: {sorted(eksik)}")

    belge.save(CIKTI)
    return belge


if __name__ == "__main__":
    b = donustur()
    print(f"Olusturuldu: {CIKTI}")
    print(f"  paragraf  : {len(b.paragraphs)}")
    print(f"  tablo     : {len(b.tables)}")
    print(f"  bolum     : {len(b.sections)}")
    print(f"  boyut     : {os.path.getsize(CIKTI):,} bayt")
