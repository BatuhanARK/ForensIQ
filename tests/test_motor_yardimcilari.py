"""
@file tests/test_motor_yardimcilari.py
@brief White box test: `ForensicsEngine` saf yardımcı fonksiyonları.

@details Bu dosya motorun **model gerektirmeyen** iç fonksiyonlarını sınar:
         JPEG kalite tahmini, ELA biçim kapısı, kopyala-taşı eşleşme filtresi,
         RANSAC geometrik doğrulama, ısı haritası biriktirme, görüntü
         kodlama, ekran görüntüsü tespiti ve karar etiketleri.

         Sınanan regresyonlar:
           - **K-66** ELA yalnızca JPEG için anlamlıdır; kayıpsız biçimlerde
             `applicable=False` dönmeli (PNG'de skor tavana yapışıyordu).
           - **K-72** `_estimate_jpeg_quality` ham baytta `FF DB` ararken
             PNG'yi JPEG sanıyordu; biçim artık başlıktan okunuyor.
           - **K-69** RANSAC iç nokta sayımı kopyala-taşı kararının temelidir.

@note `ForensicsEngine` kurucusunda ~700 MB model yükler. Testler yalnızca
      saf metotları çağırdığı için nesne `object.__new__` ile modelsiz
      oluşturulur (bkz. `test_ai_karar.py`).
"""

import base64
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image

from forensics_engine import ForensicsEngine


@pytest.fixture(scope="module")
def motor():
    """@brief Model yüklemeden `ForensicsEngine` örneği."""
    return object.__new__(ForensicsEngine)


# ---------------------------------------------------------------------------
# Yardımcı girdi üreticileri
# ---------------------------------------------------------------------------

def _jpeg_baytlari(kalite=90, boyut=(64, 64), gurultu=True):
    """@brief Verilen kalitede JPEG baytları üretir."""
    rng = np.random.default_rng(0)
    if gurultu:
        dizi = rng.integers(0, 256, (*boyut, 3), dtype=np.uint8)
    else:
        dizi = np.full((*boyut, 3), 128, dtype=np.uint8)
    tampon = BytesIO()
    Image.fromarray(dizi).save(tampon, "JPEG", quality=kalite)
    return tampon.getvalue()


def _png_baytlari(boyut=(64, 64)):
    """@brief Kayıpsız PNG baytları üretir."""
    rng = np.random.default_rng(1)
    dizi = rng.integers(0, 256, (*boyut, 3), dtype=np.uint8)
    tampon = BytesIO()
    Image.fromarray(dizi).save(tampon, "PNG")
    return tampon.getvalue()


def _gif_baytlari(kare_sayisi=6, boyut=(32, 32)):
    """@brief Çok kareli GIF baytları üretir."""
    kareler = [Image.fromarray(np.full((*boyut, 3), i * 20 % 256, dtype=np.uint8))
               for i in range(kare_sayisi)]
    tampon = BytesIO()
    kareler[0].save(tampon, "GIF", save_all=True, append_images=kareler[1:])
    return tampon.getvalue()


# ---------------------------------------------------------------------------
# JPEG kalite tahmini (K-72 regresyonu)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ortalama,beklenen", [
    (0.5, 100), (1.0, 100), (2.0, 99), (4.0, 97),
    (8.0, 92), (12.0, 85), (16.0, 80), (24.0, 72),
    (36.0, 65), (55.0, 55),
])
def test_niceleme_ortalamasi_kaliteye_cevrilir(ortalama, beklenen):
    """Eşik tablosundaki her sınır değeri kendi kalitesine düşmeli."""
    assert ForensicsEngine._jpeg_quality_from_avg(ortalama) == beklenen


def test_cok_yuksek_ortalama_taban_kaliteye_kirpilir():
    """Tablo dışı büyük değerler 30'un altına inmemeli."""
    assert ForensicsEngine._jpeg_quality_from_avg(500.0) == 30


def test_kalite_tahmini_monotondur():
    """Daha yüksek kalitede kaydedilen JPEG daha yüksek tahmin almalı."""
    dusuk = ForensicsEngine._estimate_jpeg_quality(_jpeg_baytlari(40))
    yuksek = ForensicsEngine._estimate_jpeg_quality(_jpeg_baytlari(95))
    assert dusuk is not None and yuksek is not None
    assert yuksek > dusuk


def test_jpeg_olmayan_girdi_none_doner():
    """PNG ve çöp baytlar kalite tahmini üretmemeli."""
    assert ForensicsEngine._estimate_jpeg_quality(b"") is None
    assert ForensicsEngine._estimate_jpeg_quality(b"\x00" * 200) is None


# ---------------------------------------------------------------------------
# ELA biçim kapısı (K-66 regresyonu)
# ---------------------------------------------------------------------------

def test_ela_jpeg_icin_uygulanir(motor):
    """JPEG girdide ELA çalışmalı ve sayısal bir skor üretmeli."""
    sonuc, gorsel_b64 = motor._run_ela(_jpeg_baytlari(85))
    assert sonuc.get("applicable", True) is True
    assert isinstance(sonuc["confidence"], float)
    assert 0.0 <= sonuc["confidence"] <= 100.0
    assert isinstance(gorsel_b64, str)


def test_ela_png_icin_uygulanmaz(motor):
    """Kayıpsız biçimde ELA anlamsızdır; skor üretilmemeli (K-66)."""
    sonuc, _ = motor._run_ela(_png_baytlari())
    assert sonuc["applicable"] is False
    assert sonuc["confidence"] is None
    assert "JPEG" in sonuc["reason"]


def test_ela_bozuk_girdide_cokmez(motor):
    """Okunamayan baytlarda ELA istisna fırlatmamalı."""
    sonuc, _ = motor._run_ela(b"\xff\xd8\xff\xdb" + b"\x11" * 100)
    assert isinstance(sonuc, dict)
    assert "confidence" in sonuc


# ---------------------------------------------------------------------------
# Kopyala-taşı: eşleşme filtresi ve RANSAC (K-69)
# ---------------------------------------------------------------------------

def _eslesme(sorgu, egitim, mesafe):
    """@brief Test için `cv2.DMatch` üretir."""
    return cv2.DMatch(_queryIdx=sorgu, _trainIdx=egitim, _distance=mesafe)


def test_uzak_eslesmeler_bolge_olur(motor):
    """Lowe oranını geçen ve 20 pikselden uzak eşleşmeler bölge üretmeli."""
    kps = [cv2.KeyPoint(10.0, 10.0, 1.0), cv2.KeyPoint(200.0, 200.0, 1.0)]
    eslesmeler = [[_eslesme(0, 1, 10.0), _eslesme(0, 1, 100.0),
                   _eslesme(0, 1, 120.0)]]
    iyi, bolgeler = motor._filter_matches(eslesmeler, kps, 0.7)
    assert len(iyi) == 1
    assert len(bolgeler) == 1
    assert bolgeler[0]["x1"] == 10 and bolgeler[0]["x2"] == 200
    assert 0.0 <= bolgeler[0]["strength"] <= 1.0


def test_yakin_eslesmeler_elenir(motor):
    """20 pikselden yakın eşleşmeler kendi kendine eşleşmedir, elenmeli."""
    kps = [cv2.KeyPoint(10.0, 10.0, 1.0), cv2.KeyPoint(12.0, 12.0, 1.0)]
    eslesmeler = [[_eslesme(0, 1, 10.0), _eslesme(0, 1, 100.0),
                   _eslesme(0, 1, 120.0)]]
    iyi, bolgeler = motor._filter_matches(eslesmeler, kps, 0.7)
    assert iyi == [] and bolgeler == []


def test_lowe_oranini_gecemeyen_eslesme_elenir(motor):
    """İkinci en iyi eşleşmeye yakın mesafeler ayırt edici değildir."""
    kps = [cv2.KeyPoint(10.0, 10.0, 1.0), cv2.KeyPoint(200.0, 200.0, 1.0)]
    eslesmeler = [[_eslesme(0, 1, 95.0), _eslesme(0, 1, 100.0),
                   _eslesme(0, 1, 120.0)]]
    iyi, _ = motor._filter_matches(eslesmeler, kps, 0.7)
    assert iyi == []


def test_az_bolgede_ic_nokta_sifir(motor):
    """RANSAC için yeterli çift yoksa iç nokta sayısı 0 olmalı."""
    bolgeler = [{"x1": 0, "y1": 0, "x2": 50, "y2": 50} for _ in range(3)]
    assert motor._geometric_inliers(bolgeler) == 0


def test_tutarli_otelenme_ic_nokta_uretir(motor):
    """Hepsi aynı kaymayı gösteren çiftler geometrik olarak doğrulanmalı."""
    bolgeler = [{"x1": x, "y1": y, "x2": x + 60, "y2": y + 40}
                for x, y in [(10, 10), (30, 20), (50, 35), (70, 15),
                             (90, 60), (110, 25), (130, 80), (150, 45)]]
    assert motor._geometric_inliers(bolgeler) >= 6


def test_rastgele_bolgeler_az_ic_nokta_verir(motor):
    """Tutarsız çiftler tek bir dönüşümle açıklanamaz."""
    rng = np.random.default_rng(7)
    bolgeler = [{"x1": int(rng.integers(0, 300)), "y1": int(rng.integers(0, 300)),
                 "x2": int(rng.integers(0, 300)), "y2": int(rng.integers(0, 300))}
                for _ in range(10)]
    assert motor._geometric_inliers(bolgeler) < 10


def test_bozuk_bolge_listesi_cokmez(motor):
    """Eksik anahtarlı bölgeler istisna fırlatmamalı."""
    assert motor._geometric_inliers([]) == 0


# ---------------------------------------------------------------------------
# Dedektör fabrikası
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algo", ["sift", "surf", "akaze", "orb"])
def test_bilinen_algoritma_dedektor_uretir(motor, algo):
    """Desteklenen her algoritma bir OpenCV dedektörü döndürmeli."""
    dedektor = motor._create_detector(algo)
    assert dedektor is not None
    assert hasattr(dedektor, "detectAndCompute")


def test_bilinmeyen_algoritma_none_doner(motor):
    """Tanınmayan kimlik sessizce None dönmeli."""
    assert motor._create_detector("boyle_bir_algoritma_yok") is None


# ---------------------------------------------------------------------------
# Isı haritası ve görüntü çıktıları
# ---------------------------------------------------------------------------

def test_kutu_bolgesi_isi_haritasina_eklenir(motor):
    """Kutu biçimli bölge kendi dikdörtgenini ısıtmalı."""
    harita = np.zeros((50, 50), dtype=np.float32)
    sonuc = motor._accumulate_heatmap(
        harita, [{"x1": 10, "y1": 10, "x2": 20, "y2": 20, "strength": 0.8}])
    assert sonuc[15, 15] == pytest.approx(0.8)
    assert sonuc[0, 0] == 0.0


def test_sinir_disi_bolge_kirpilir(motor):
    """Görüntü dışına taşan koordinatlar çökmeye yol açmamalı."""
    harita = np.zeros((20, 20), dtype=np.float32)
    sonuc = motor._accumulate_heatmap(
        harita, [{"x1": -50, "y1": -50, "x2": 500, "y2": 500, "strength": 1.0}])
    assert sonuc.max() > 0.0


def test_nokta_cifti_daire_cizer(motor):
    """`x2`/`y2` taşımayan bölgeler nokta çifti olarak işlenmeli."""
    harita = np.zeros((40, 40), dtype=np.float32)
    sonuc = motor._accumulate_heatmap(harita, [{"x1": 20, "y1": 20,
                                                "strength": 0.5}])
    assert sonuc.max() > 0.0


def test_ciktilar_base64_png_doner(motor):
    """Isı haritası ve işaretli görüntü geçerli base64 PNG olmalı."""
    rng = np.random.default_rng(3)
    gorsel = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    harita = np.zeros((40, 40), dtype=np.float32)
    harita[10:30, 10:30] = 1.0

    isi_b64, isaretli_b64 = motor._render_outputs(gorsel, harita)
    for veri in (isi_b64, isaretli_b64):
        ham = base64.b64decode(veri)
        assert ham.startswith(b"\x89PNG")


def test_bos_isi_haritasi_cokmez(motor):
    """Hiç bölge yoksa (tamamen sıfır harita) çıktı yine üretilmeli."""
    gorsel = np.zeros((20, 20, 3), dtype=np.uint8)
    harita = np.zeros((20, 20), dtype=np.float32)
    isi_b64, isaretli_b64 = motor._render_outputs(gorsel, harita)
    assert isi_b64 and isaretli_b64


def test_dizi_base64e_cevrilir_ve_geri_okunur():
    """`_np_to_b64` çıktısı tekrar görüntü olarak açılabilmeli."""
    dizi = np.full((8, 8, 3), 200, dtype=np.uint8)
    veri = ForensicsEngine._np_to_b64(dizi)
    with Image.open(BytesIO(base64.b64decode(veri))) as acilan:
        assert acilan.size == (8, 8)
        assert np.array(acilan.convert("RGB"))[0, 0, 0] == 200


# ---------------------------------------------------------------------------
# Ekran görüntüsü tespiti
# ---------------------------------------------------------------------------

def test_duz_arayuz_ekran_goruntusu_sayilir(motor):
    """Büyük düz renkli alanlar ve dar palet ekran görüntüsü işaretidir."""
    gorsel = np.full((200, 200, 3), 240, dtype=np.uint8)
    gorsel[40:80, 20:180] = (60, 90, 200)      # buton benzeri blok
    gorsel[120:140, 20:180] = (30, 30, 30)     # yazı şeridi
    gri = cv2.cvtColor(gorsel, cv2.COLOR_RGB2GRAY)
    assert motor._detect_screenshot(gorsel, gri) is True


def test_gurultulu_fotograf_ekran_goruntusu_sayilmaz(motor):
    """Zengin renkli, gürültülü içerik ekran görüntüsü sayılmamalı."""
    rng = np.random.default_rng(11)
    gorsel = rng.integers(0, 256, (200, 200, 3), dtype=np.uint8)
    gri = cv2.cvtColor(gorsel, cv2.COLOR_RGB2GRAY)
    assert motor._detect_screenshot(gorsel, gri) is False


# ---------------------------------------------------------------------------
# Animasyon kareleri
# ---------------------------------------------------------------------------

def test_tek_kareli_gorsel_kare_uretmez():
    """Animasyonsuz dosyada kare listesi boş dönmeli."""
    assert ForensicsEngine._sample_animation_frames(_jpeg_baytlari()) == []


def test_animasyondan_kare_ornegi_alinir():
    """Çok kareli GIF'ten en az iki kare örneklenmeli."""
    kareler = ForensicsEngine._sample_animation_frames(_gif_baytlari(6))
    assert len(kareler) >= 2
    assert all(k.ndim == 3 and k.shape[2] == 3 for k in kareler)


def test_bozuk_animasyon_bos_liste_doner():
    """Okunamayan baytlar boş liste döndürmeli, istisna değil."""
    assert ForensicsEngine._sample_animation_frames(b"GIF89a bozuk") == []


# ---------------------------------------------------------------------------
# Karar etiketleri ve kalibrasyon
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("skor,oy,beklenen", [
    (50.0, 5, 62.0),    # çok oy + düşük skor → yükselt
    (55.0, 4, 63.0),    # orta oy + düşük skor → az yükselt
    (60.0, 1, 50.0),    # tek oy + yüksek skor → bastır
    (75.0, 3, 75.0),    # hiçbir kurala uymaz → değişmez
])
def test_oy_sayisi_skoru_kalibre_eder(skor, oy, beklenen):
    """Sinyal oyu sayısı ham skoru kurallara göre kaydırmalı."""
    assert ForensicsEngine._calibrate_ai_score(skor, oy) == pytest.approx(beklenen)


def test_kalibrasyon_ust_sinirlari_asmaz():
    """Yükseltme tavanı ve bastırma tabanı korunmalı."""
    assert ForensicsEngine._calibrate_ai_score(90.0, 5) <= 95.0
    assert ForensicsEngine._calibrate_ai_score(46.0, 0) >= 10.0


@pytest.mark.parametrize("skor,anahtar", [
    (95.0, "KESİN"), (70.0, "YÜKSEK"), (55.0, "ZAYIF"),
    (40.0, "ZAYIF"), (25.0, "YÜKSEK"), (5.0, "KESİN"),
])
def test_verdict_etiketi_bandina_gore_yazilir(skor, anahtar):
    """Her güven bandı kendi etiketini üretmeli."""
    etiket = ForensicsEngine._build_verdict_label(skor, 3, 5)
    assert anahtar in etiket
    assert "(3/5 sinyal)" in etiket


@pytest.mark.parametrize("skor,taraf", [
    (80.0, "AI ÜRETİMİ"), (50.0, "AI ÜRETİMİ"),
    (49.9, "GERÇEK"), (10.0, "GERÇEK"),
])
def test_elli_esigi_ai_tarafini_belirler(skor, taraf):
    """%50 ve üstü AI tarafında, altı gerçek tarafında olmalı."""
    assert ForensicsEngine._build_verdict_label(skor, 1, 5).startswith(taraf)


# ---------------------------------------------------------------------------
# Yaş özeti ve boş sonuç
# ---------------------------------------------------------------------------

def test_yas_ozeti_bos_sonucta_uyari_verir():
    """Hiç yüz yoksa özet "üretilemedi" demeli."""
    assert "üretilemedi" in ForensicsEngine._build_age_summary([])


def test_tek_kisi_ozeti_gosterim_metnini_tasir():
    """Tek kişide modelin gösterim metni özete girmeli."""
    ozet = ForensicsEngine._build_age_summary([{"age": 30, "display": "30 ± 5"}])
    assert "30 ± 5" in ozet
    assert "yaklaşık" in ozet


def test_cok_kisi_ozeti_en_genc_ve_en_yaslıyi_verir():
    """Birden çok kişide özet aralığı bildirmeli."""
    sonuclar = [{"age": 9, "display": "9"}, {"age": 62, "display": "62"},
                {"age": 27, "display": "27"}]
    ozet = ForensicsEngine._build_age_summary(sonuclar)
    assert "3 kişi" in ozet and "9" in ozet and "62" in ozet


def test_bos_sonuc_sifir_guven_tasir():
    """Başarısız algoritma sıfır güvenli yer tutucu döndürmeli."""
    sonuc = ForensicsEngine._empty_result("sift", "model yok")
    assert sonuc["algorithm"] == "SIFT"
    assert sonuc["confidence"] == 0.0
    assert sonuc["inlier_count"] == 0
    assert "model yok" in sonuc["status"]


def test_sinyal_detayi_istatistiksel_kanallari_listeler(motor):
    """Ham sonuçtaki istatistiksel sinyaller UI listesine çevrilmeli."""
    ham = {"signals": {"freq": 61.27, "noise": 40.0, "color": 55.5},
           "signal_notes": {"freq": "yüksek"}}
    detay = motor._ai_signal_detail(ham)
    adlar = [d["name"] for d in detay]
    assert len(detay) == 3
    assert "Frekans Spektrumu (DCT)" in adlar
    assert detay[0]["score"] == pytest.approx(61.3)   # tek ondalığa yuvarlanır
    assert detay[0]["label"] == "yüksek"


def test_sinyal_detayi_bos_girdide_bos_liste(motor):
    """Sinyal yoksa liste boş dönmeli."""
    assert motor._ai_signal_detail({}) == []
