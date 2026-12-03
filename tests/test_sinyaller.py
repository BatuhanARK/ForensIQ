"""
@file tests/test_sinyaller.py
@brief White box test: `ForensicsEngine` istatistiksel AI sinyalleri (8 kanal).

@details Her sinyal `(skor, açıklama)` ikilisi döndürür ve kendi `try/except`
         bloğunda hatayı yutup nötr 50.0 döner. Bu tasarım tek bir sinyalin
         çökmesinin analizi durdurmamasını sağlar — ama **sessiz bozulmaya**
         da açıktır: ölü bir sinyal fark edilmeden sürekli 50.0 üretir.

         Bu yüzden testler iki şeyi birden sınar:
           1. **Sözleşme** — her sinyal her girdide geçerli bir ikili döndürür,
              skor 0-100 aralığında, açıklama boş değil, sonuç deterministik.
           2. **Ayırt edicilik** — sinyalin gerçekten *bir şey ölçtüğü*. Düz bir
              yüzey ile gürültülü bir doku farklı skor almalı. Yalnızca
              sözleşmeyi sınamak ölü bir sinyali yakalayamaz.

@warning `_signal_blocking_artifact` şu an **ölü**: çağırdığı
         `_collect_boundary_diffs_h/_v` yardımcıları kodda **hiç tanımlı
         değil**. Her çağrıda `AttributeError` oluşuyor, `except` bunu yutuyor
         ve sinyal daima 50.0 dönüyor. İlgili test `xfail` ile işaretlendi;
         kusur giderilince test kendiliğinden "beklenmedik başarı" verir.

@note Model dosyası gerektirmez; nesne `object.__new__` ile oluşturulur.
"""

import cv2
import numpy as np
import pytest

from forensics_engine import ForensicsEngine


@pytest.fixture(scope="module")
def motor():
    """@brief Model yüklemeden `ForensicsEngine` örneği."""
    return object.__new__(ForensicsEngine)


# ---------------------------------------------------------------------------
# Sentetik girdiler
# ---------------------------------------------------------------------------

def _duz(boyut=256, deger=128):
    """@brief Tek renkli düz yüzey."""
    return np.full((boyut, boyut, 3), deger, dtype=np.uint8)


def _gurultu(boyut=256, tohum=0):
    """@brief Tamamen rastgele renkli gürültü."""
    rng = np.random.default_rng(tohum)
    return rng.integers(0, 256, (boyut, boyut, 3), dtype=np.uint8)


def _gradyan(boyut=256):
    """@brief Soldan sağa düzgün geçişli gradyan."""
    satir = np.linspace(0, 255, boyut, dtype=np.uint8)
    return np.dstack([np.tile(satir, (boyut, 1))] * 3)


def _dama(boyut=256, kare=16):
    """@brief Keskin kenarlı dama tahtası — blok sınırı üretir."""
    y, x = np.mgrid[0:boyut, 0:boyut]
    desen = (((y // kare) + (x // kare)) % 2 * 255).astype(np.uint8)
    return np.dstack([desen] * 3)


def _gri(img):
    """@brief RGB diziden gri kanal."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


## Gri kanal alan sinyaller
GRI_SINYALLER = [
    "_signal_dct_kurtosis",
    "_signal_noise_residual",
    "_signal_lbp_entropy",
    "_signal_fft_beta",
    "_signal_glcm_homogeneity",
    "_signal_blocking_artifact",
]

## Renkli dizi alan sinyaller
RENKLI_SINYALLER = [
    "_signal_chromatic_aberration",
    "_signal_saturation_kurtosis",
]

TUM_SINYALLER = GRI_SINYALLER + RENKLI_SINYALLER

GIRDILER = [
    pytest.param(_duz, id="duz_yuzey"),
    pytest.param(_gurultu, id="gurultu"),
    pytest.param(_gradyan, id="gradyan"),
    pytest.param(_dama, id="dama_tahtasi"),
]


def _cagir(motor, ad, img):
    """@brief Sinyali doğru kanalla çağırır."""
    fonk = getattr(motor, ad)
    return fonk(_gri(img) if ad in GRI_SINYALLER else img)


# ---------------------------------------------------------------------------
# 1) Sözleşme: her sinyal her girdide geçerli ikili döndürür
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ad", TUM_SINYALLER)
@pytest.mark.parametrize("uretici", GIRDILER)
def test_sinyal_gecerli_ikili_doner(motor, ad, uretici):
    """Her sinyal `(0-100 arası float, boş olmayan açıklama)` döndürmeli."""
    skor, aciklama = _cagir(motor, ad, uretici())
    assert isinstance(skor, float), f"{ad}: skor float değil"
    assert 0.0 <= skor <= 100.0, f"{ad}: skor aralık dışı ({skor})"
    assert isinstance(aciklama, str) and aciklama.strip(), f"{ad}: açıklama boş"


@pytest.mark.parametrize("ad", TUM_SINYALLER)
def test_sinyal_deterministik(motor, ad):
    """Aynı girdi iki kez verildiğinde aynı sonuç dönmeli."""
    img = _gurultu(tohum=42)
    assert _cagir(motor, ad, img) == _cagir(motor, ad, img.copy())


# 1x1 gibi dejeneratif girdilerde numpy varyans/bolme uyarisi verir; burada
# sinanan sey "cokmemesi", uyari uretmemesi degil.
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("ad", TUM_SINYALLER)
@pytest.mark.parametrize("boyut", [1, 2, 8, 33])
def test_sinyal_kucuk_goruntude_cokmez(motor, ad, boyut):
    """Çok küçük görüntülerde istisna fırlatılmamalı."""
    skor, aciklama = _cagir(motor, ad, _duz(boyut))
    assert 0.0 <= skor <= 100.0
    assert aciklama


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("ad", TUM_SINYALLER)
@pytest.mark.parametrize("deger", [0, 255])
def test_sinyal_uc_degerlerde_cokmez(motor, ad, deger):
    """Tamamen siyah / tamamen beyaz görüntü varyansı sıfırdır; bölme
    hatası ya da NaN üretmemeli."""
    skor, _ = _cagir(motor, ad, _duz(64, deger))
    assert np.isfinite(skor)


# ---------------------------------------------------------------------------
# 2) Ayırt edicilik: sinyal gerçekten bir şey ölçüyor mu
# ---------------------------------------------------------------------------

AYIRT_EDICI = [
    pytest.param("_signal_lbp_entropy", id="lbp_entropi"),
    pytest.param("_signal_glcm_homogeneity", id="glcm_homojenlik"),
    pytest.param("_signal_dct_kurtosis", id="dct_kurtosis"),
    pytest.param("_signal_saturation_kurtosis", id="doygunluk_kurtosis"),
    pytest.param("_signal_chromatic_aberration", id="kromatik_sapma"),
    pytest.param("_signal_noise_residual", id="gurultu_kalintisi"),
    pytest.param("_signal_fft_beta", id="fft_beta"),
    pytest.param("_signal_blocking_artifact", id="blok_artefakti",
                 marks=pytest.mark.xfail(
                     strict=True,
                     reason="Ölü sinyal: _collect_boundary_diffs_h/_v kodda "
                            "tanımlı değil, sinyal daima 50.0 nötr dönüyor")),
]


@pytest.mark.parametrize("ad", AYIRT_EDICI)
def test_sinyal_girdilere_gore_degisir(motor, ad):
    """Sinyal dört farklı girdide **en az iki farklı** skor üretmeli.

    Bu testin asıl işi sessizce ölmüş bir sinyali yakalamaktır: `except`
    bloğuna düşen bir sinyal her girdide aynı nötr 50.0'ı döndürür ve
    sözleşme testlerini sorunsuz geçer.

    Hangi girdi çiftinin ayrıştığı sinyale göre değişir — örneğin
    `_signal_fft_beta` için düz yüzey ile gürültü aynı banda düşer (ikisi de
    1/f olmayan spektrum), ayrım gradyanda ortaya çıkar. Bu yüzden belirli
    bir çift değil, **çeşitlilik** sınanır.
    """
    skorlar = {_cagir(motor, ad, uretici.values[0]())[0]
               for uretici in GIRDILER}
    assert len(skorlar) >= 2, (
        f"{ad}: dört farklı girdide tek bir skor ({skorlar}) üretti — "
        f"sinyal ölü olabilir")


def test_dokusuz_yuzey_yuksek_lbp_skoru_alir(motor):
    """LBP entropisi düşük olan yapay düzlük, AI tarafında skor almalı."""
    duz_skor, _ = motor._signal_lbp_entropy(_gri(_duz()))
    gurultu_skor, _ = motor._signal_lbp_entropy(_gri(_gurultu()))
    assert duz_skor > gurultu_skor


def test_homojen_yuzey_yuksek_glcm_skoru_alir(motor):
    """GLCM homojenliği düz yüzeyde yüksek, zengin dokuda düşük olmalı."""
    duz_skor, _ = motor._signal_glcm_homogeneity(_gri(_duz()))
    gurultu_skor, _ = motor._signal_glcm_homogeneity(_gri(_gurultu()))
    assert duz_skor > gurultu_skor


def test_gri_goruntude_doygunluk_sinirli_notu(motor):
    """Renksiz görüntüde doygunluk analizi sınırlı olduğunu bildirmeli."""
    _, aciklama = motor._signal_saturation_kurtosis(_duz())
    assert "doygunluk" in aciklama.lower()


# ---------------------------------------------------------------------------
# 3) Sekiz sinyalin birleştirilmesi
# ---------------------------------------------------------------------------

def test_coklu_sinyal_tam_rapor_uretir(motor):
    """Birleştirici sözleşmeye uygun bir karar sözlüğü döndürmeli."""
    img = _gurultu()
    sonuc = motor._detect_ai_generated_multisignal(img, _gri(img))
    assert set(sonuc) >= {"generated", "confidence", "signal_detail",
                          "verdict_label"}
    assert isinstance(sonuc["generated"], bool)
    assert 0.0 <= sonuc["confidence"] <= 100.0
    assert sonuc["verdict_label"]


def test_coklu_sinyal_sekiz_kanali_listeler(motor):
    """Rapor sekiz sinyalin de detayını taşımalı."""
    img = _gurultu()
    sonuc = motor._detect_ai_generated_multisignal(img, _gri(img))
    assert len(sonuc["signal_detail"]) == 8
    for kanal in sonuc["signal_detail"]:
        assert kanal["name"] and kanal["label"]
        assert 0.0 <= kanal["score"] <= 100.0


def test_coklu_sinyal_karar_guvenle_tutarli(motor):
    """`generated` bayrağı %55 eşiğiyle tutarlı olmalı."""
    for uretici in (_duz, _gurultu, _gradyan, _dama):
        img = uretici()
        sonuc = motor._detect_ai_generated_multisignal(img, _gri(img))
        assert sonuc["generated"] == (sonuc["confidence"] >= 55.0)


def test_coklu_sinyal_deterministik(motor):
    """Aynı görüntü iki kez analiz edilince aynı güven çıkmalı."""
    img = _dama()
    ilk = motor._detect_ai_generated_multisignal(img, _gri(img))
    ikinci = motor._detect_ai_generated_multisignal(img.copy(), _gri(img))
    assert ilk["confidence"] == ikinci["confidence"]
