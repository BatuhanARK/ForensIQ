"""
@file tools/olc_comofod.py
@brief CoMoFoD veri setiyle US-2 (kopyala-yapıştır sahteciliği) ölçümü.

@details
  Projedeki tüm sayılar bugüne kadar **kendi topladığımız 27 görselden**
  geliyordu. US-2 ise hiç sayısal olarak ölçülmemişti. Bu betik, Zagreb
  Üniversitesi'nin **CoMoFoD** veri setini kullanarak o boşluğu kapatır.

  Veri seti adlandırması:
  - `NNN_O.png` → özgün görüntü  (etiket: sahte DEĞİL)
  - `NNN_F.png` → sahte görüntü  (etiket: sahte)
  - `NNN_B.png`, `NNN_M.png` → maskeler (bu ölçümde kullanılmaz)
  - `NNN_F_JC1.png` gibi son ekler → son-işlem görmüş değişkeler (M-2 için)

  **Karar kuralı bire bir üründen alınır** (`forensics_engine.py`):
  @code
      aggregate = ortalama(sift, surf, akaze, orb, ela)
      tampered  = aggregate > 35.0
  @endcode
  Betik bu eşiği değiştirmez; sadece ölçer. Ayrıca her algoritmanın
  **tek başına** ne yapacağı da raporlanır ki karşılaştırma yapılabilsin.

  Modeller yüklenmez: `ForensicsEngine` `object.__new__` ile kurulur ve
  yalnızca eşleştiriciler atanır (testlerdeki yöntemin aynısı). Böylece
  1,9 GB model dosyası olmadan, saniyeler içinde başlar.

  Kullanım:
  @code
      python tools/olc_comofod.py <veri_seti_klasoru> [--limit N] [--json CIKTI]
  @endcode

@note Veri seti akademik kullanım içindir, yeniden dağıtılamaz; bu yüzden
      depo dışında tutulur ve betiğe **yol argümanı** olarak verilir.
@author ImageForensics Team
@version 1.0.0
"""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

for _akis in (sys.stdout, sys.stderr):
    if hasattr(_akis, "reconfigure"):
        try:
            _akis.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK))
## Komut satirindan gelen yollarin dogrulayicilari (SonarQube CWE-22).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from olc_ortak import cikti_yolu, veri_koku  # noqa: E402

## Ölçülecek algoritmalar — üründeki sırayla.
ALGORITMALAR = ("sift", "surf", "akaze", "orb")

## Üründeki karar eşiği — **koda gömülmez, üründen okunur**.
##
## Daha önce burada 35.0 sabiti vardı; ürün değişince betik eski kuralı
## ölçmeye devam etti ve sonuç yanıltıcı çıktı. Artık tek kaynak
## `forensics_engine`.
def _urun_esigi() -> float:
    from forensics_engine import COPY_MOVE_THRESHOLD
    return float(COPY_MOVE_THRESHOLD)


KARAR_ESIGI = _urun_esigi()

## Dosya adı deseni: 001_O.png / 001_F.png / 001_F_JC3.png
AD_DESENI = re.compile(r"^(\d{3})_([OFBM])(?:_([A-Z]{2})(\d+))?$", re.I)


def motor_kur():
    """
    @brief `ForensicsEngine`'i **model yüklemeden** kurar.
    @return Yalnızca kopyala-yapıştır ve ELA için hazır motor nesnesi.
    """
    import cv2
    from forensics_engine import ForensicsEngine

    motor = object.__new__(ForensicsEngine)
    motor.bf_matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    motor.bf_hamming = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    motor._ai_detector = None
    motor._metadata_inspector = None
    motor._person_detector = None
    motor._age_estimator = None
    motor._medium_classifier = None
    return motor


def gorselleri_tara(kok: Path, son_islem: bool = False) -> list:
    """
    @brief Veri seti klasöründen ölçülecek görselleri toplar.

    @param kok       Veri setinin açıldığı klasör.
    @param son_islem True ise son-işlem görmüş değişkeler de alınır (M-2).
    @return          `(yol, etiket, kume_no, son_islem_kodu)` demetleri;
                     etiket 1 = sahte, 0 = özgün.
    """
    bulunan = []
    for yol in sorted(kok.rglob("*")):
        if yol.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".bmp"):
            continue
        es = AD_DESENI.match(yol.stem)
        if not es:
            continue
        kume, tur, kod, _ = es.group(1), es.group(2).upper(), es.group(3), es.group(4)
        if tur not in ("O", "F"):          # maskeler ölçüme girmez
            continue
        if kod and not son_islem:          # temel ölçümde yalnızca ham görseller
            continue
        if not kod and son_islem:
            continue
        bulunan.append((yol, 1 if tur == "F" else 0, kume, kod or "-"))
    return bulunan


def tek_gorsel_olc(motor, yol: Path) -> dict:
    """
    @brief Tek bir görsel için dört algoritmayı ve ELA'yı çalıştırır.

    @param motor `motor_kur()` ile kurulmuş motor.
    @param yol   Görsel dosyası.
    @return      Algoritma adı → güven skoru; ayrıca `aggregate` ve `sure`.
    """
    import cv2
    import numpy as np

    ham = yol.read_bytes()
    dizi = cv2.imdecode(np.frombuffer(ham, np.uint8), cv2.IMREAD_COLOR)
    if dizi is None:
        return {"hata": "görüntü çözülemedi"}
    gri = cv2.cvtColor(dizi, cv2.COLOR_BGR2GRAY)

    basla = time.perf_counter()
    skorlar = {}
    ic_noktalar = []
    for algo in ALGORITMALAR:
        sonuc = motor._run_keypoint_detector(algo, gri, dizi)
        skorlar[algo] = float(sonuc.get("confidence", 0.0))
        ic_noktalar.append(sonuc.get("inlier_count", 0))

    # ELA artık **karara katılmaz** (ölçümle saptandı: Cohen d = -0,00).
    # Yine de raporlanır ki değeri izlenebilsin.
    ela_sonuc, _ = motor._run_ela(ham)
    ela_skor = ela_sonuc.get("confidence")
    skorlar["ela"] = float(ela_skor) if ela_skor is not None else float("nan")
    skorlar["ela_uygulanabilir"] = bool(ela_sonuc.get("applicable", False))

    # Üründeki kural (forensics_engine.analyze_image ile birebir):
    # ham iç-nokta ortalaması -> güven yüzdesi, kırpma ortalamadan sonra.
    from forensics_engine import COPY_MOVE_MIN_INLIERS
    ort_ic = sum(ic_noktalar) / len(ic_noktalar) if ic_noktalar else 0.0
    skorlar["ic_nokta_ort"] = ort_ic
    skorlar["aggregate"] = min(100.0, ort_ic / COPY_MOVE_MIN_INLIERS * KARAR_ESIGI)
    skorlar["sure"] = time.perf_counter() - basla
    return skorlar


def olcumu_calistir(kok: Path, limit: int = 0, son_islem: bool = False) -> dict:
    """
    @brief Veri setinin tamamında ölçümü yürütür.

    @param kok       Veri seti klasörü.
    @param limit     0'dan büyükse yalnızca ilk N görsel ölçülür (deneme için).
    @param son_islem M-2 ölçümü (son-işlem görmüş değişkeler).
    @return          Ham sonuç sözlüğü.
    """
    gorseller = gorselleri_tara(kok, son_islem=son_islem)
    if limit:
        gorseller = gorseller[:limit]
    if not gorseller:
        raise SystemExit(f"HATA: {kok} içinde uygun görsel bulunamadı.")

    print(f"  {len(gorseller)} görsel bulundu "
          f"({sum(1 for g in gorseller if g[1] == 1)} sahte, "
          f"{sum(1 for g in gorseller if g[1] == 0)} özgün)")

    motor = motor_kur()
    kayitlar = []
    basla = time.perf_counter()

    for i, (yol, etiket, kume, kod) in enumerate(gorseller, 1):
        skor = tek_gorsel_olc(motor, yol)
        if "hata" in skor:
            print(f"    atlandı: {yol.name} ({skor['hata']})")
            continue
        kayitlar.append({"dosya": yol.name, "etiket": etiket,
                         "kume": kume, "son_islem": kod, **skor})
        if i % 25 == 0 or i == len(gorseller):
            gecen = time.perf_counter() - basla
            print(f"    {i}/{len(gorseller)}  ({gecen:.0f} sn, "
                  f"{gecen / i:.2f} sn/görsel)")

    return {"kok": str(kok), "kayit_sayisi": len(kayitlar), "kayitlar": kayitlar}


def _sayac(kayitlar: list, skor_adi: str, esik: float) -> dict:
    """
    @brief Verilen skor ve eşikle karışıklık matrisini hesaplar.

    @param kayitlar Ölçüm kayıtları.
    @param skor_adi Hangi skorun kullanılacağı ("aggregate", "sift"…).
    @param esik     Karar eşiği.
    @return         DP/YP/DN/YN sayıları ve türetilmiş oranlar.
    """
    dp = yp = dn = yn = 0
    for k in kayitlar:
        tahmin = k[skor_adi] > esik
        gercek = k["etiket"] == 1
        if gercek and tahmin:
            dp += 1
        elif gercek and not tahmin:
            yn += 1
        elif not gercek and tahmin:
            yp += 1
        else:
            dn += 1

    toplam = dp + yp + dn + yn
    sahte = dp + yn
    ozgun = dn + yp
    return {
        "dogru_pozitif": dp, "yanlis_pozitif": yp,
        "dogru_negatif": dn, "yanlis_negatif": yn,
        "duyarlilik": round(100.0 * dp / sahte, 1) if sahte else None,
        "ozgulluk":   round(100.0 * dn / ozgun, 1) if ozgun else None,
        "dogruluk":   round(100.0 * (dp + dn) / toplam, 1) if toplam else None,
        "kesinlik":   round(100.0 * dp / (dp + yp), 1) if (dp + yp) else None,
    }


def ozet_yaz(sonuc: dict) -> dict:
    """
    @brief Ölçüm sonuçlarını özetler ve ekrana basar.
    @param sonuc `olcumu_calistir()` çıktısı.
    @return      Özet sözlüğü.
    """
    kayitlar = sonuc["kayitlar"]
    if not kayitlar:
        raise SystemExit("HATA: hiç kayıt yok.")

    urun = _sayac(kayitlar, "aggregate", KARAR_ESIGI)
    print("\n" + "=" * 66)
    print(f"  ÜRÜNÜN KARARI  (seçilen algoritmaların ortalaması > {KARAR_ESIGI})")
    print("=" * 66)
    print(f"  Doğruluk     : {urun['dogruluk']}%")
    print(f"  Duyarlılık   : {urun['duyarlilik']}%   (sahteyi yakalama)")
    print(f"  Özgüllük     : {urun['ozgulluk']}%   (özgünü rahat bırakma)")
    print(f"  Kesinlik     : {urun['kesinlik']}%")
    print(f"  DP/YP/DN/YN  : {urun['dogru_pozitif']}/{urun['yanlis_pozitif']}"
          f"/{urun['dogru_negatif']}/{urun['yanlis_negatif']}")

    print("\n" + "-" * 66)
    print(f"  ALGORİTMALAR TEK BAŞINA (aynı {KARAR_ESIGI} eşiğiyle)")
    print("-" * 66)
    print(f"  {'algoritma':<12}{'doğruluk':>10}{'duyarlılık':>13}{'özgüllük':>11}"
          f"{'ort. skor':>12}")
    tekil = {}
    for algo in (*ALGORITMALAR, "ela"):
        # ELA, JPEG olmayan görsellerde NaN döner; bu kayıtlar elenir.
        # (`x == x` deyimi yerine açık kontrol — SonarQube S1764)
        gecerli = [k for k in kayitlar if math.isfinite(k[algo])]
        if not gecerli:
            print(f"  {algo.upper():<12}{'uygulanamaz':>46}")
            continue
        s = _sayac(gecerli, algo, KARAR_ESIGI)
        ort = sum(k[algo] for k in gecerli) / len(gecerli)
        tekil[algo] = {**s, "ortalama_skor": round(ort, 2)}
        print(f"  {algo.upper():<12}{str(s['dogruluk']) + '%':>10}"
              f"{str(s['duyarlilik']) + '%':>13}{str(s['ozgulluk']) + '%':>11}"
              f"{ort:>12.1f}")

    sahte_ort = [k["aggregate"] for k in kayitlar if k["etiket"] == 1]
    ozgun_ort = [k["aggregate"] for k in kayitlar if k["etiket"] == 0]
    print("\n" + "-" * 66)
    print("  SKOR DAĞILIMI (aggregate)")
    print("-" * 66)
    if sahte_ort:
        print(f"  sahte  (n={len(sahte_ort)}): ortalama {sum(sahte_ort)/len(sahte_ort):.1f}"
              f"  en düşük {min(sahte_ort):.1f}  en yüksek {max(sahte_ort):.1f}")
    if ozgun_ort:
        print(f"  özgün  (n={len(ozgun_ort)}): ortalama {sum(ozgun_ort)/len(ozgun_ort):.1f}"
              f"  en düşük {min(ozgun_ort):.1f}  en yüksek {max(ozgun_ort):.1f}")

    sure = sum(k["sure"] for k in kayitlar) / len(kayitlar)
    print(f"\n  Görsel başına süre: {sure:.2f} sn (4 algoritma + ELA)")

    return {"urun": urun, "tekil": tekil,
            "esik": KARAR_ESIGI, "gorsel_basina_sn": round(sure, 3),
            "sahte_n": len(sahte_ort), "ozgun_n": len(ozgun_ort)}


def main() -> int:
    """
    @brief Komut satırı girişi.
    @return Çıkış kodu.
    """
    ayristirici = argparse.ArgumentParser(
        description="CoMoFoD ile US-2 (kopyala-yapıştır) ölçümü")
    ayristirici.add_argument("klasor", help="Veri setinin açıldığı klasör")
    ayristirici.add_argument("--limit", type=int, default=0,
                             help="Yalnızca ilk N görseli ölç (deneme için)")
    ayristirici.add_argument("--son-islem", action="store_true",
                             help="Son-işlem görmüş değişkeleri ölç (M-2)")
    ayristirici.add_argument("--json", default=None,
                             help="Ham sonuçların yazılacağı JSON dosyası")
    arg = ayristirici.parse_args()

    # Komut satırından gelen yollar ölçümden ÖNCE doğrulanır: hatalı bir
    # --json yüzünden saatler süren bir ölçüm sonunda kaybedilmesin.
    try:
        kok = veri_koku(arg.klasor)
        json_hedefi = cikti_yolu(arg.json) if arg.json else None
    except ValueError as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2

    print(f"CoMoFoD ölçümü — {kok}")
    sonuc = olcumu_calistir(kok, limit=arg.limit, son_islem=arg.son_islem)
    ozet = ozet_yaz(sonuc)

    if json_hedefi:
        hedef = json_hedefi
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_text(json.dumps({"ozet": ozet, **sonuc},
                                    ensure_ascii=False, indent=2),
                         encoding="utf-8")
        print(f"\n  Ham sonuçlar: {hedef}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
