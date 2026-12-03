"""
@file tests/test_ai_istatistik.py
@brief White box test: `AIDetector` istatistiksel kanalı ve birleştirme (US-3).

@details `AIDetector` üç kanaldan oluşur: CLIP zero-shot, derin model ve
         **her zaman aktif** istatistiksel analiz. Bu dosya yalnızca üçüncü
         kanalı ve kanalları birleştiren mantığı sınar — model dosyası
         gerektirmez.

         Sınanan davranışlar:
           - Beş istatistiksel sinyalin (frekans, gürültü, renk, kenar, doku)
             eşik tabloları ve sözleşmeleri.
           - Birleştirme ağırlıkları: iki model varsa `%65 CLIP + %35 derin`,
             sonra `%82 semantik + %18 istatistiksel`.
           - **Model dosyası yoksa sistem çökmez**, yalnız istatistiksel skor
             döner ve `model_count` 0 olur (K-23).

@note `AIDetector.__init__` CLIP yükler; testler saf metotları çağırdığı için
      nesne `object.__new__` ile modelsiz oluşturulur.
"""

import cv2
import numpy as np
import pytest

import ai_detector
from ai_detector import (
    AIDetector,
    _score_channel_corr,
    _score_dnr,
    _score_kurtosis_dark,
    _score_kurtosis_normal,
)


@pytest.fixture(scope="module")
def dedektor():
    """@brief Model yüklemeden `AIDetector` örneği."""
    return object.__new__(AIDetector)


def _duz(boyut=256, deger=128):
    """@brief Tek renkli düz yüzey."""
    return np.full((boyut, boyut, 3), deger, dtype=np.uint8)


def _gurultu(boyut=256, tohum=0):
    """@brief Rastgele renkli gürültü."""
    rng = np.random.default_rng(tohum)
    return rng.integers(0, 256, (boyut, boyut, 3), dtype=np.uint8)


def _gradyan(boyut=256):
    """@brief Düzgün geçişli gradyan."""
    satir = np.linspace(0, 255, boyut, dtype=np.uint8)
    return np.dstack([np.tile(satir, (boyut, 1))] * 3)


def _gri(img):
    """@brief RGB diziden gri kanal."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


GIRDILER = [
    pytest.param(_duz, id="duz_yuzey"),
    pytest.param(_gurultu, id="gurultu"),
    pytest.param(_gradyan, id="gradyan"),
]


# ---------------------------------------------------------------------------
# Eşik tabloları (saf fonksiyonlar)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kurt,beklenen", [
    (0.0, 80.0), (2.9, 80.0), (3.0, 55.0), (9.9, 55.0),
    (10.0, 30.0), (24.9, 30.0), (25.0, 8.0), (59.9, 8.0), (60.0, 0.0),
])
def test_karanlik_sahne_kurtosis_esikleri(kurt, beklenen):
    """Karanlık sahne tablosunun her bandı kendi skorunu vermeli."""
    assert _score_kurtosis_dark(kurt) == beklenen


@pytest.mark.parametrize("kurt,beklenen", [
    (0.0, 85.0), (4.9, 85.0), (5.0, 65.0), (17.9, 65.0),
    (18.0, 42.0), (44.9, 42.0), (45.0, 12.0), (99.9, 12.0), (100.0, 0.0),
])
def test_normal_sahne_kurtosis_esikleri(kurt, beklenen):
    """Normal parlaklık tablosunun her bandı kendi skorunu vermeli."""
    assert _score_kurtosis_normal(kurt) == beklenen


def test_karanlik_tablo_normalden_muhafazakar():
    """Aynı kurtosis değerinde karanlık sahne daha düşük skor almalı.

    Karanlık sahnelerde gürültü doğal olarak bastırılır; aynı ölçüm daha az
    kanıt değeri taşır.
    """
    for kurt in (0.0, 4.0, 12.0, 30.0, 70.0):
        assert _score_kurtosis_dark(kurt) <= _score_kurtosis_normal(kurt)


@pytest.mark.parametrize("dnr,jpeg,beklenen", [
    (0.05, False, 70.0), (0.09, True, 70.0),
    (0.10, False, 50.0), (0.17, True, 50.0),
    (0.20, True, 15.0),          # JPEG'de aynı ölçüm daha az kanıt
    (0.20, False, 35.0),
    (0.50, False, 0.0),
])
def test_gurultu_detay_orani_esikleri(dnr, jpeg, beklenen):
    """Gürültü/detay oranı bandı ve JPEG toleransı doğru uygulanmalı."""
    assert _score_dnr(dnr, jpeg) == beklenen


@pytest.mark.parametrize("corr,bypass,beklenen", [
    (0.99, False, 50.0), (0.93, False, 50.0),
    (0.90, False, 30.0), (0.80, False, 15.0), (0.50, False, 0.0),
    (0.99, True, 10.0),          # bypass: neredeyse hiç kanıt sayılmaz
    (0.90, True, 0.0),
])
def test_kanal_korelasyonu_esikleri(corr, bypass, beklenen):
    """Renk kanalı korelasyonu bandı ve bypass kuralı doğru olmalı."""
    assert _score_channel_corr(corr, bypass) == beklenen


@pytest.mark.parametrize("x,beklenen", [
    (50.0, 50.0),     # merkez
    (100.0, 99.0),    # sağ uç
    (0.0, 1.0),       # sol uç
])
def test_sigmoid_merkez_ve_uclar(x, beklenen):
    """Kalibrasyon eğrisi merkezde %50, uçlarda doyuma gitmeli."""
    assert AIDetector._sigmoid(x) == pytest.approx(beklenen, abs=1.0)


def test_sigmoid_artan_fonksiyondur():
    """Daha yüksek ham skor daha yüksek kalibre skor vermeli."""
    degerler = [AIDetector._sigmoid(x) for x in range(0, 101, 10)]
    assert degerler == sorted(degerler)


# ---------------------------------------------------------------------------
# Beş sinyal: sözleşme
# ---------------------------------------------------------------------------

GRI_ANALIZLER = ["_freq_analysis", "_noise_analysis", "_edge_analysis",
                 "_texture_analysis"]
RENKLI_ANALIZLER = ["_color_analysis"]
TUM_ANALIZLER = GRI_ANALIZLER + RENKLI_ANALIZLER


def _analiz_cagir(dedektor, ad, img):
    """@brief Analizi doğru kanalla çağırır."""
    fonk = getattr(dedektor, ad)
    return fonk(_gri(img) if ad in GRI_ANALIZLER else img)


@pytest.mark.parametrize("ad", TUM_ANALIZLER)
@pytest.mark.parametrize("uretici", GIRDILER)
def test_analiz_skor_ve_not_doner(dedektor, ad, uretici):
    """Her analiz `score` ve `note` taşıyan bir sözlük döndürmeli."""
    sonuc = _analiz_cagir(dedektor, ad, uretici())
    assert isinstance(sonuc, dict)
    assert 0.0 <= float(sonuc["score"]) <= 100.0
    assert isinstance(sonuc.get("note", ""), str)


@pytest.mark.parametrize("ad", TUM_ANALIZLER)
def test_analiz_deterministik(dedektor, ad):
    """Aynı görüntü aynı skoru vermeli."""
    img = _gurultu(tohum=5)
    assert (_analiz_cagir(dedektor, ad, img)["score"]
            == _analiz_cagir(dedektor, ad, img.copy())["score"])


# 1x1 gibi dejeneratif girdilerde numpy varyans/bolme uyarisi verir; burada
# sinanan sey "cokmemesi", uyari uretmemesi degil.
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("ad", TUM_ANALIZLER)
@pytest.mark.parametrize("boyut", [1, 4, 17])
def test_analiz_kucuk_goruntude_cokmez(dedektor, ad, boyut):
    """Çok küçük görüntüde istisna fırlatılmamalı."""
    sonuc = _analiz_cagir(dedektor, ad, _duz(boyut))
    assert 0.0 <= float(sonuc["score"]) <= 100.0


@pytest.mark.parametrize("ad", TUM_ANALIZLER)
def test_analiz_girdilere_gore_degisir(dedektor, ad):
    """Analiz üç farklı girdide en az iki farklı skor üretmeli.

    Hep aynı skoru veren bir analiz sessizce ölmüş olabilir (sinyaller
    hatayı yutup nötr değer döndürüyor).
    """
    skorlar = {_analiz_cagir(dedektor, ad, u.values[0]())["score"]
               for u in GIRDILER}
    assert len(skorlar) >= 2, f"{ad}: tek skor üretti ({skorlar})"


def test_frekans_analizi_parlaklik_bildirir(dedektor):
    """Frekans analizi notunda parlaklık değeri taşınmalı.

    `_statistical_analysis` bu değeri nottan **düzenli ifadeyle** okuyor;
    biçim bozulursa karanlık sahne düzeltmesi sessizce devre dışı kalır.
    """
    not_metni = dedektor._freq_analysis(_gri(_gurultu()))["note"]
    assert "bright=" in not_metni


def test_gurultu_analizi_jpeg_ve_laplace_bildirir(dedektor):
    """Gürültü analizi notu `jpeg=` ve `lap_s=` alanlarını taşımalı."""
    not_metni = dedektor._noise_analysis(_gri(_gurultu()))["note"]
    assert "jpeg=" in not_metni
    assert "lap_s=" in not_metni


# ---------------------------------------------------------------------------
# İstatistiksel kanalın tamamı
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("uretici", GIRDILER)
def test_istatistiksel_analiz_tam_rapor_uretir(dedektor, uretici):
    """Beş sinyal birleşip kalibre bir güven skoru vermeli."""
    img = uretici()
    sonuc = dedektor._statistical_analysis(img, _gri(img))
    assert set(sonuc) >= {"confidence", "raw", "signals", "notes"}
    assert 0.0 <= sonuc["confidence"] <= 100.0
    assert set(sonuc["signals"]) == {"freq", "noise", "color", "edge", "texture"}
    assert set(sonuc["notes"]) == set(sonuc["signals"])


def test_istatistiksel_analiz_deterministik(dedektor):
    """Aynı görüntü aynı güveni vermeli."""
    img = _gradyan()
    ilk = dedektor._statistical_analysis(img, _gri(img))
    ikinci = dedektor._statistical_analysis(img.copy(), _gri(img))
    assert ilk["confidence"] == ikinci["confidence"]


# ---------------------------------------------------------------------------
# Gerekçe metni
# ---------------------------------------------------------------------------

def test_gerekce_yuksek_sinyalleri_listeler(dedektor):
    """60'ın üzerindeki sinyaller gerekçede adlandırılmalı."""
    gerekce = dedektor._build_reason(
        {"signals": {"freq": 90.0, "noise": 70.0, "color": 10.0,
                     "edge": 5.0, "texture": 0.0}})
    assert "frequency" in gerekce and "noise" in gerekce
    assert "color" not in gerekce


def test_gerekce_sinyal_yoksa_temiz_mesaj(dedektor):
    """Hiçbir sinyal eşiği geçmezse "imza yok" denmeli."""
    gerekce = dedektor._build_reason(
        {"signals": {"freq": 10.0, "noise": 5.0, "color": 0.0,
                     "edge": 0.0, "texture": 0.0}})
    assert "no clear AI signature" == gerekce


def test_gerekce_bos_girdide_cokmez(dedektor):
    """Sinyal sözlüğü eksikse gerekçe yine üretilmeli."""
    assert dedektor._build_reason({}) == "no clear AI signature"


# ---------------------------------------------------------------------------
# Kanal birleştirme (K-23: model yoksa çökme)
# ---------------------------------------------------------------------------

def _istatistik(guven=40.0):
    """@brief Test için istatistiksel analiz sonucu üretir."""
    return {"confidence": guven, "raw": guven,
            "signals": {"freq": guven, "noise": guven, "color": 0.0,
                        "edge": 0.0, "texture": 0.0},
            "notes": {}}


def _model_sonucu(guven, ad="Derin Model"):
    """@brief Test için semantik model sonucu üretir."""
    return {"confidence": guven, "reason": "test", "name": ad,
            "architecture": "test-mimari"}


def test_model_yoksa_yalniz_istatistik_kullanilir(dedektor):
    """Hiç semantik model yoksa skor istatistiksel kanala eşit olmalı."""
    sonuc = dedektor._combine(_istatistik(37.0), None, None)
    assert sonuc["confidence"] == pytest.approx(37.0)
    assert sonuc["semantic_conf"] is None
    assert sonuc["model_count"] == 0
    assert sonuc["method"] == "İstatistiksel Analiz"


def test_tek_model_dogrudan_semantik_skordur(dedektor):
    """Yalnız CLIP varsa semantik skor CLIP skorudur."""
    sonuc = dedektor._combine(_istatistik(50.0), _model_sonucu(80.0), None)
    assert sonuc["semantic_conf"] == pytest.approx(80.0)
    assert sonuc["model_count"] == 1
    beklenen = 80.0 * ai_detector.W_SEMANTIC + 50.0 * ai_detector.W_STAT
    assert sonuc["confidence"] == pytest.approx(round(beklenen, 2))


def test_iki_model_agirlikli_ortalanir(dedektor):
    """İki model varsa aralarında `%65 CLIP + %35 derin` uygulanmalı."""
    sonuc = dedektor._combine(_istatistik(50.0),
                              _model_sonucu(100.0), _model_sonucu(0.0))
    beklenen_semantik = 100.0 * (1.0 - ai_detector.W_DEEP_VS_CLIP)
    assert sonuc["semantic_conf"] == pytest.approx(beklenen_semantik, abs=0.01)
    assert sonuc["model_count"] == 2


def test_istatistiksel_kanal_daima_listelenir(dedektor):
    """`model_scores` istatistiksel kanalı her durumda içermeli."""
    for clip, deep in ((None, None), (_model_sonucu(60.0), None),
                       (_model_sonucu(60.0), _model_sonucu(40.0))):
        sonuc = dedektor._combine(_istatistik(), clip, deep)
        anahtarlar = [m["key"] for m in sonuc["model_scores"]]
        assert "statistical" in anahtarlar
        assert sonuc["model_count"] == len(sonuc["model_scores"]) - 1


@pytest.mark.parametrize("guven,beklenen", [
    (80.0, True), (50.1, True), (50.0, False), (10.0, False),
])
def test_karar_elli_esigine_gore_verilir(dedektor, guven, beklenen):
    """`generated` bayrağı %50 eşiğinin üstünde doğru olmalı."""
    sonuc = dedektor._combine(_istatistik(guven), None, None)
    assert sonuc["generated"] is beklenen


def test_semantik_kanal_istatistikten_agir_basar(dedektor):
    """Semantik ağırlık istatistikten büyük olmalı — birleşim ona yakınsar."""
    assert ai_detector.W_SEMANTIC > ai_detector.W_STAT
    sonuc = dedektor._combine(_istatistik(0.0), _model_sonucu(100.0), None)
    assert sonuc["confidence"] > 50.0
