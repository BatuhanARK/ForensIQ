"""
@file tools/olc_comofod_dayaniklilik.py
@brief M-2: Kopyala-yapıştır tespitinin **son-işlemeye dayanıklılığı**.

@details
  M-1 (`olc_comofod.py`) sistemin ham görsellerdeki doğruluğunu ölçer.
  Gerçek hayatta görseller paylaşılırken sıkıştırılır, yeniden boyutlanır,
  filtre uygulanır. Bu betik şu soruyu yanıtlar:

  > **Hangi bozma, tespiti ne kadar bozuyor?**

  CoMoFoD her görselin altı bozma türünde kopyalarını içerir:

  | Kod | Bozma | Seviye |
  |-----|-------|--------|
  | `JC` | JPEG sıkıştırma | 9 (kalite 20→100) |
  | `IB` | Bulanıklaştırma | 3 |
  | `NA` | Gürültü ekleme | 3 |
  | `BC` | Parlaklık değişimi | 3 |
  | `CR` | Renk azaltma | 3 |
  | `CA` | Kontrast düzenleme | 3 |

  Her (tür, seviye) için 200 sahte + 200 özgün görsel vardır; toplam 9.600.

  Karar kuralı **üründen okunur**; betik hiçbir eşiği kendi içinde taşımaz.

  Kullanım:
  @code
      python tools/olc_comofod_dayaniklilik.py <klasor> [--isci N] [--json CIKTI]
  @endcode

@note 16 çekirdekli bir makinede ~8 dakika sürer. Her işçi süreç kendi
      motorunu kurar (OpenCV dedektörleri süreçler arasında paylaşılamaz).
@author ImageForensics Team
@version 1.0.0
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

for _akis in (sys.stdout, sys.stderr):
    if hasattr(_akis, "reconfigure"):
        try:
            _akis.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK))
sys.path.insert(0, str(_KOK / "tools"))
## Komut satirindan gelen yollarin dogrulayicilari (SonarQube CWE-22).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from olc_ortak import cikti_yolu, veri_koku  # noqa: E402

## Bozma kodları → okunabilir ad.
BOZMA_ADLARI = {
    "JC": "JPEG sıkıştırma",
    "IB": "Bulanıklaştırma",
    "NA": "Gürültü ekleme",
    "BC": "Parlaklık değişimi",
    "CR": "Renk azaltma",
    "CA": "Kontrast düzenleme",
}

## JPEG sıkıştırma seviyesi → kalite faktörü (veri seti belgelerinden).
JC_KALITE = {1: 20, 2: 30, 3: 40, 4: 50, 5: 60,
             6: 70, 7: 80, 8: 90, 9: 100}

## Dosya adı: 001_F_JC3.jpg
AD_DESENI = re.compile(r"^(\d{3})_([OF])_([A-Z]{2})(\d+)$", re.I)

ALGORITMALAR = ("sift", "surf", "akaze", "orb")

## Her işçi süreçte bir kez kurulan motor.
_MOTOR = None


def _isci_kur():
    """@brief İşçi sürecin kendi motorunu kurar (model yüklemeden)."""
    global _MOTOR
    import olc_comofod as o
    _MOTOR = o.motor_kur()


def _tek_gorsel(gorev):
    """
    @brief Tek görseli ölçer (işçi süreçte çalışır).

    @param gorev `(yol, etiket, bozma, seviye)` demeti.
    @return      Ölçüm kaydı sözlüğü.
    """
    import cv2
    import numpy as np
    from forensics_engine import COPY_MOVE_MIN_INLIERS, COPY_MOVE_THRESHOLD

    yol, etiket, bozma, seviye = gorev
    try:
        ham = Path(yol).read_bytes()
        dizi = cv2.imdecode(np.frombuffer(ham, np.uint8), cv2.IMREAD_COLOR)
        if dizi is None:
            return None
        gri = cv2.cvtColor(dizi, cv2.COLOR_BGR2GRAY)

        # Algoritma hatası (örn. bellek yetersizliği) `_empty_result` ile
        # **0 güven** döndürür. Bu, sessizce "sahtecilik yok" demektir ve
        # ölçümü bozar. Bu yüzden durum alanı denetlenir ve hatalı kayıt
        # ölçüme alınmaz.
        sonuclar = [_MOTOR._run_keypoint_detector(a, gri, dizi)
                    for a in ALGORITMALAR]
        hatali = [r for r in sonuclar if r.get("status") != "ok"]
        if hatali:
            return {"basarisiz": True, "bozma": bozma, "seviye": seviye,
                    "sebep": hatali[0].get("reason", "bilinmeyen")}

        ic = [r.get("inlier_count", 0) for r in sonuclar]
        ort = sum(ic) / len(ic)
        skor = min(100.0, ort / COPY_MOVE_MIN_INLIERS * COPY_MOVE_THRESHOLD)
        return {"basarisiz": False, "bozma": bozma, "seviye": seviye,
                "etiket": etiket, "skor": skor,
                "tahmin": int(skor > COPY_MOVE_THRESHOLD)}
    except Exception as exc:                       # pragma: no cover
        print(f"    hata {Path(yol).name}: {exc}", file=sys.stderr)
        return None


def gorevleri_topla(kok: Path, kume_limiti: int = 0) -> list:
    """
    @brief Son-işlem görmüş tüm görselleri (tür, seviye) etiketiyle toplar.

    @param kok          Veri seti klasörü.
    @param kume_limiti  0'dan büyükse yalnızca ilk N görsel kümesi alınır.
    @return             Görev demetleri listesi.
    """
    gorevler = []
    for yol in sorted(kok.iterdir()):
        if yol.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        es = AD_DESENI.match(yol.stem)
        if not es:
            continue
        kume, tur, bozma, seviye = es.groups()
        if kume_limiti and int(kume) > kume_limiti:
            continue
        gorevler.append((str(yol), 1 if tur.upper() == "F" else 0,
                         bozma.upper(), int(seviye)))
    return gorevler


def _olcu(kayitlar: list) -> dict:
    """
    @brief Kayıt kümesinden doğruluk / duyarlılık / özgüllük hesaplar.
    @param kayitlar Ölçüm kayıtları.
    @return         Oran sözlüğü.
    """
    dp = sum(1 for r in kayitlar if r["etiket"] == 1 and r["tahmin"] == 1)
    yn = sum(1 for r in kayitlar if r["etiket"] == 1 and r["tahmin"] == 0)
    dn = sum(1 for r in kayitlar if r["etiket"] == 0 and r["tahmin"] == 0)
    yp = sum(1 for r in kayitlar if r["etiket"] == 0 and r["tahmin"] == 1)
    toplam = dp + yn + dn + yp
    return {
        "n": toplam,
        "dogruluk": round(100.0 * (dp + dn) / toplam, 1) if toplam else None,
        "duyarlilik": round(100.0 * dp / (dp + yn), 1) if (dp + yn) else None,
        "ozgulluk": round(100.0 * dn / (dn + yp), 1) if (dn + yp) else None,
    }


def main() -> int:
    """
    @brief Komut satırı girişi.
    @return Çıkış kodu.
    """
    ayr = argparse.ArgumentParser(description="M-2: son-işlemeye dayanıklılık")
    ayr.add_argument("klasor")
    # Her işçi SIFT'in kendine-eşleştirmesini yapar; bu bellek yoğundur.
    # 12 işçiyle denendiğinde OpenCV "Insufficient memory" verdi (makinede
    # 15,2 GB RAM'in yalnızca 3,7 GB'ı boştu). Varsayılan muhafazakâr tutuldu.
    ayr.add_argument("--isci", type=int, default=3,
                     help="İşçi süreç sayısı (bellek yoğun; varsayılan 3)")
    ayr.add_argument("--kume-limiti", type=int, default=0)
    ayr.add_argument("--json", default=None)
    arg = ayr.parse_args()

    # Komut satırından gelen yollar ölçümden ÖNCE doğrulanır: hatalı bir
    # --json yüzünden saatler süren bir ölçüm sonunda kaybedilmesin.
    try:
        kok = veri_koku(arg.klasor)
        json_hedefi = cikti_yolu(arg.json) if arg.json else None
    except ValueError as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2

    from forensics_engine import COPY_MOVE_MIN_INLIERS, COPY_MOVE_THRESHOLD
    gorevler = gorevleri_topla(kok, arg.kume_limiti)
    print(f"M-2 dayanıklılık ölçümü")
    print(f"  {len(gorevler)} görsel · {arg.isci} işçi süreç")
    print(f"  Karar kuralı (üründen): iç-nokta ort. > {COPY_MOVE_MIN_INLIERS} "
          f"(güven > {COPY_MOVE_THRESHOLD})\n")

    basla = time.perf_counter()
    kayitlar = []
    basarisizlar = []
    with Pool(processes=arg.isci, initializer=_isci_kur) as havuz:
        for i, kayit in enumerate(havuz.imap_unordered(_tek_gorsel, gorevler,
                                                       chunksize=8), 1):
            if kayit is None:
                basarisizlar.append({"sebep": "görüntü çözülemedi"})
            elif kayit.get("basarisiz"):
                basarisizlar.append(kayit)
            else:
                kayitlar.append(kayit)
            if i % 1000 == 0 or i == len(gorevler):
                g = time.perf_counter() - basla
                print(f"    {i}/{len(gorevler)}  ({g:.0f} sn, "
                      f"{i / g:.0f} görsel/sn)")

    # --- Başarısızlık denetimi ---
    if basarisizlar:
        print(f"\n  ⚠️  {len(basarisizlar)} görsel ölçülemedi "
              f"(ilk sebep: {basarisizlar[0].get('sebep')})")
        oran = 100.0 * len(basarisizlar) / max(len(gorevler), 1)
        if oran > 1.0:
            print(f"  ⛔ Başarısızlık oranı %{oran:.1f} — sonuçlar GÜVENİLİR DEĞİL.")
            print("     Daha az işçi süreçle tekrar deneyin: --isci 2")
            return 3
    else:
        print("\n  Tüm görseller başarıyla ölçüldü.")

    # --- Gruplama ---
    gruplar = defaultdict(list)
    for r in kayitlar:
        gruplar[(r["bozma"], r["seviye"])].append(r)

    print("\n" + "=" * 76)
    print("  BOZMA TÜRÜ × SEVİYE")
    print("=" * 76)
    print(f"  {'bozma':<22}{'seviye':>8}{'n':>7}{'doğruluk':>11}"
          f"{'duyarlılık':>13}{'özgüllük':>11}")
    print("  " + "-" * 72)

    ozet = {}
    for bozma in ("JC", "IB", "NA", "BC", "CR", "CA"):
        seviyeler = sorted(s for (b, s) in gruplar if b == bozma)
        for sev in seviyeler:
            o = _olcu(gruplar[(bozma, sev)])
            etiket = (f"q={JC_KALITE.get(sev, sev)}" if bozma == "JC" else str(sev))
            ozet[f"{bozma}{sev}"] = {**o, "bozma": BOZMA_ADLARI[bozma],
                                     "seviye_etiketi": etiket}
            print(f"  {BOZMA_ADLARI[bozma]:<22}{etiket:>8}{o['n']:>7}"
                  f"{str(o['dogruluk']) + '%':>11}"
                  f"{str(o['duyarlilik']) + '%':>13}"
                  f"{str(o['ozgulluk']) + '%':>11}")
        print("  " + "-" * 72)

    print("\n" + "=" * 76)
    print("  BOZMA TÜRÜ TOPLAMI (seviyeler birleşik)")
    print("=" * 76)
    tur_ozet = {}
    for bozma in ("JC", "IB", "NA", "BC", "CR", "CA"):
        hepsi = [r for r in kayitlar if r["bozma"] == bozma]
        o = _olcu(hepsi)
        tur_ozet[bozma] = {**o, "ad": BOZMA_ADLARI[bozma]}
        print(f"  {BOZMA_ADLARI[bozma]:<22}{o['n']:>7}"
              f"{str(o['dogruluk']) + '%':>11}"
              f"{str(o['duyarlilik']) + '%':>13}"
              f"{str(o['ozgulluk']) + '%':>11}")

    gecen = time.perf_counter() - basla
    print(f"\n  Toplam {len(kayitlar)} görsel, {gecen:.0f} sn "
          f"({len(kayitlar) / gecen:.0f} görsel/sn)")

    if json_hedefi:
        hedef = json_hedefi
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_text(json.dumps(
            {"esik_ic_nokta": COPY_MOVE_MIN_INLIERS,
             "seviye_ozeti": ozet, "tur_ozeti": tur_ozet,
             "kayit_sayisi": len(kayitlar)},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Özet: {hedef}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
