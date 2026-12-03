"""
@file tests/test_metadata_okuma.py
@brief White box test: metadata okuma yolları — EXIF / PNG-text / XMP / C2PA (US-4).

@details `test_metadata_inspector.py` saf karar mantığını (IPTC sıralaması,
         kontrol karakteri temizliği) sınar. Bu dosya ise **okuma yollarını**
         çalıştırır: bir dosyanın baytlarından rapora giden tüm boru hattı.

         Sınanan davranışlar:
           - Her metadata bloğu (EXIF, PNG tEXt, XMP, IPTC, GIF comment) kendi
             fixture'ında **gerçekten okunuyor** ve doğru verdict'e götürüyor.
           - Kamera izi sayımı AI etiketi olmayan gerçek fotoğrafı ayırt ediyor.
           - Bozuk / kesik / boş baytlar **çökmeden** rapor döndürüyor.
           - CBOR metin dizesi çözümü üç uzunluk biçimini de tanıyor (K-83).

@note Model dosyası gerektirmez. Fixture'lar `tests/make_fixtures.py` ile
      üretilmiştir; etiketleri bilinen kontrollü örneklerdir.
"""

from pathlib import Path

import pytest

from metadata_inspector import MetadataInspector

FIXTURE_DIZINI = Path(__file__).resolve().parent / "fixtures"
GORSEL_DIZINI = Path(__file__).resolve().parent.parent / "images" / "testing"

GORSEL_UZANTILARI = (".jpg", ".jpeg", ".png", ".gif", ".webp")


@pytest.fixture(scope="module")
def inceleyici():
    """@brief Tek bir `MetadataInspector` örneği (durumsuzdur, paylaşılabilir)."""
    return MetadataInspector()


def _oku(inceleyici, ad):
    """@brief Fixture dosyasını okuyup raporunu döndürür."""
    return inceleyici.inspect((FIXTURE_DIZINI / ad).read_bytes())


# ---------------------------------------------------------------------------
# TC-04b: Her metadata bloğu kendi fixture'ında okunuyor mu
# ---------------------------------------------------------------------------

## (dosya, beklenen verdict, beklenen biçim, okunması beklenen blok)
FIXTURE_BEKLENTILERI = [
    ("exif_midjourney.jpg", "ai_signature", "JPEG", "exif"),
    ("png_sd_params.png",   "ai_suspect",   "PNG",  "png_text"),
    ("xmp_c2pa_ai.jpg",     "ai_signature", "JPEG", "xmp"),
    ("gif_comment_ai.gif",  "ai_signature", "GIF",  "comment"),
    ("camera_photo.jpg",    "camera_evidence", "JPEG", "exif"),
    ("photoshop_edited.jpg", "no_trace",    "JPEG", "exif"),
    ("clean_no_meta.jpg",   "stripped",     "JPEG", None),
]


@pytest.mark.parametrize("ad,verdict,bicim,blok", FIXTURE_BEKLENTILERI,
                         ids=[f[0] for f in FIXTURE_BEKLENTILERI])
def test_fixture_dogru_verdict_uretir(inceleyici, ad, verdict, bicim, blok):
    """Her fixture kendi metadata bloğundan beklenen karara varmalı."""
    rapor = _oku(inceleyici, ad)
    assert rapor["verdict"] == verdict, f"{ad}: {rapor['verdict_label']}"
    assert rapor["file_format"] == bicim
    if blok is not None:
        assert rapor["blocks"][blok] is True, (
            f"{ad}: '{blok}' bloğu okunmadı — okunan: "
            f"{[k for k, v in rapor['blocks'].items() if v]}")


def test_temizlenmis_dosyada_hicbir_blok_yok(inceleyici):
    """Metadata'sı silinmiş dosyada hiçbir blok okunmamalı."""
    rapor = _oku(inceleyici, "clean_no_meta.jpg")
    assert not any(rapor["blocks"].values())
    assert rapor["metadata_stripped"] is True
    assert rapor["ai_tag_found"] is False


# ---------------------------------------------------------------------------
# Üretici / düzenleyici çıkarımı
# ---------------------------------------------------------------------------

def test_exif_ureticisi_adlandirilir(inceleyici):
    """EXIF'teki AI imzası ürün adına çevrilmeli, ham metin olarak değil."""
    rapor = _oku(inceleyici, "exif_midjourney.jpg")
    assert "Midjourney" in rapor["generators"]
    assert rapor["confidence"] > 90.0


def test_retus_yazilimi_ai_uretici_sayilmaz(inceleyici):
    """Photoshop izi `editors`'a gitmeli, `generators`'a değil (K-30)."""
    rapor = _oku(inceleyici, "photoshop_edited.jpg")
    assert "Adobe Photoshop" in rapor["editors"]
    assert rapor["generators"] == []
    assert rapor["ai_tag_found"] is False


def test_xmp_c2pa_firefly_okunur(inceleyici):
    """XMP + IPTC taşıyan dosyada hem blok hem üretici görünmeli."""
    rapor = _oku(inceleyici, "xmp_c2pa_ai.jpg")
    assert rapor["blocks"]["xmp"] is True
    assert rapor["blocks"]["iptc"] is True
    assert "Adobe Firefly" in rapor["generators"]


# ---------------------------------------------------------------------------
# Kamera izi
# ---------------------------------------------------------------------------

def test_kamera_izi_sayilir(inceleyici):
    """Gerçek fotoğrafın kamera alanları sayılmalı ve karara götürmeli."""
    rapor = _oku(inceleyici, "camera_photo.jpg")
    kamera = rapor["camera_evidence"]
    assert kamera["present"] is True
    assert kamera["count"] >= 5
    assert kamera["fields"], "alan sözlüğü boş"


def test_ai_fixture_kamera_izi_tasimaz(inceleyici):
    """AI üretimi fixture'da kamera izi bulunmamalı."""
    rapor = _oku(inceleyici, "exif_midjourney.jpg")
    assert rapor["camera_evidence"]["count"] == 0


# ---------------------------------------------------------------------------
# Dayanıklılık: bozuk ve beklenmedik girdiler
# ---------------------------------------------------------------------------

## Kasıtlı bozuk baytlar: hiçbiri istisna fırlatmamalı.
BOZUK_GIRDILER = [
    pytest.param(b"", id="bos"),
    pytest.param(b"\x00" * 64, id="sifir_baytlar"),
    pytest.param(b"\xff\xd8\xff\xdb" + b"\x11" * 200, id="kesik_jpeg"),
    pytest.param(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100, id="kesik_png"),
    pytest.param(b"GIF89a" + b"\x21\xfe\x08bozuk", id="kesik_gif"),
    pytest.param(b"<?xpacket begin=" + b"\xff" * 50, id="yarim_xmp"),
    pytest.param(bytes(range(256)) * 4, id="rastgele_baytlar"),
]


@pytest.mark.parametrize("ham", BOZUK_GIRDILER)
def test_bozuk_girdi_cokmeden_rapor_doner(inceleyici, ham):
    """Bozuk baytlarda bile sözleşmeye uygun bir rapor dönmeli."""
    rapor = inceleyici.inspect(ham)
    assert isinstance(rapor, dict)
    assert "verdict" in rapor and "findings" in rapor
    assert isinstance(rapor["findings"], list)
    assert isinstance(rapor["confidence"], float)


def test_kesik_dosya_ai_uretimi_sayilmaz(inceleyici):
    """Okunamayan dosya "AI üretimi" diye işaretlenmemeli."""
    rapor = inceleyici.inspect(b"\xff\xd8\xff" + b"\x00" * 500)
    assert rapor["ai_tag_found"] is False
    assert rapor["verdict"] not in ("ai_signature", "c2pa_ai")


# ---------------------------------------------------------------------------
# Gerçek görseller üzerinde toplu okuma
# ---------------------------------------------------------------------------

GERCEK_GORSELLER = sorted(
    y for y in GORSEL_DIZINI.iterdir()
    if y.suffix.lower() in GORSEL_UZANTILARI
) if GORSEL_DIZINI.is_dir() else []


@pytest.mark.skipif(not GERCEK_GORSELLER, reason="images/testing bulunamadı")
@pytest.mark.parametrize("yol", GERCEK_GORSELLER, ids=lambda y: y.name)
def test_gercek_gorsel_okunabilir(inceleyici, yol):
    """Elimizdeki gerçek görsellerin tamamı çökmeden okunabilmeli."""
    rapor = inceleyici.inspect(yol.read_bytes())
    assert rapor["verdict"] != "error", rapor["verdict_label"]
    assert rapor["file_size_kb"] > 0


# ---------------------------------------------------------------------------
# K-83 regresyonu: CBOR metin dizesi uzunluğu
# ---------------------------------------------------------------------------

def test_cbor_kisa_metin_cozulur():
    """`0x60 + n` biçimi (n <= 23) doğrudan okunmalı."""
    metin = chr(0x60 + 5) + "Nikon"
    assert MetadataInspector._cbor_metin(metin, 0) == "Nikon"


def test_cbor_uzun_metin_cozulur():
    """`0x78` + uzunluk baytı biçimi okunmalı (23 karakterden uzun adlar)."""
    deger = "Truepic Lens SDK libc2pa C++ Library"
    metin = chr(0x78) + chr(len(deger)) + deger
    assert MetadataInspector._cbor_metin(metin, 0) == deger


def test_cbor_iki_baytlik_uzunluk_cozulur():
    """`0x79` + 2 baytlık uzunluk biçimi de tanınmalı."""
    deger = "A" * 300
    metin = chr(0x79) + chr(300 >> 8) + chr(300 & 0xFF) + deger
    assert MetadataInspector._cbor_metin(metin, 0, en_fazla=400) == deger


@pytest.mark.parametrize("metin,konum", [
    ("", 0),
    ("abc", 5),
    (chr(0x20) + "metin degil", 0),
    (chr(0x60 + 1) + "x", 0),
])
def test_cbor_gecersiz_girdi_none_doner(metin, konum):
    """Metin dizesi olmayan ya da sınır dışı konumda None dönmeli."""
    assert MetadataInspector._cbor_metin(metin, konum) is None


def test_cbor_yazdirilamayan_bayt_reddedilir():
    """İçinde kontrol karakteri olan dize yazılım adı sayılmamalı."""
    metin = chr(0x60 + 6) + "ab\x01cde"
    assert MetadataInspector._cbor_metin(metin, 0) is None
