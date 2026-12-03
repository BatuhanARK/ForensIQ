"""
@file tools/olc_us6_yas.py
@brief M-3: US-6 (yaş tahmini) hatasını UTKFace üzerinde ölçer.

@details
  Şimdiye kadar yaş hatası yalnızca kendi test setimizdeki birkaç
  görselde ölçüldü (grup fotoğrafında ~2,8 yıl, portrede ~5,7 yıl).
  UTKFace, yaşı dosya adında taşıyan ~23.700 yüz içerir ve **modelimizin
  eğitim seti değildir** (model FairFace ile eğitildi) — adil bir sınav.

  Dosya adı biçimi: `[yaş]_[cinsiyet]_[ırk]_[tarih].jpg.chip.jpg`

  Görseller zaten yüz kırpığıdır, bu yüzden yüz tespiti atlanır ve
  `AgeEstimator.estimate()` doğrudan tüm kareyle çağrılır.

  **Ölçülecek şeyin sınırı:** UTKFace **gerçek yaşı** etiketler; model
  **görünen yaşı** tahmin eder. Çıkan hata ikisinin farkını da içerir.

  Kullanım:
  @code
      python tools/olc_us6_yas.py <klasor> [--ornek N] [--json CIKTI]
  @endcode

@author ImageForensics Team
@version 1.0.0
"""

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

for _akis in (sys.stdout, sys.stderr):
    if hasattr(_akis, "reconfigure"):
        try:
            _akis.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
## Komut satirindan gelen yollarin dogrulayicilari (SonarQube CWE-22).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from olc_ortak import cikti_yolu, veri_koku  # noqa: E402

## `35_1_0_20170116...jpg.chip.jpg` → yaş 35
AD_DESENI = re.compile(r"^(\d{1,3})_(\d)_(\d)_")

## Raporda kullanılan yaş kümeleri.
KUSAKLAR = [(0, 2), (3, 9), (10, 19), (20, 29), (30, 39),
            (40, 49), (50, 59), (60, 69), (70, 120)]


def _kusak(yas: int) -> str:
    """
    @brief Yaşı rapor kuşağına yerleştirir.
    @param yas Gerçek yaş.
    @return    "20-29" gibi etiket.
    """
    for alt, ust in KUSAKLAR:
        if alt <= yas <= ust:
            return f"{alt}-{ust}" if ust < 120 else f"{alt}+"
    return "?"


def gorselleri_topla(kok: Path, ornek: int, tohum: int = 42) -> list:
    """
    @brief Görselleri toplar; `ornek` verilmişse **kuşaklara dengeli** örnekler.

    @param kok   UTKFace klasörü.
    @param ornek 0 ise tamamı; aksi hâlde yaklaşık bu kadar görsel.
    @param tohum Rastgelelik tohumu (tekrarlanabilirlik için).
    @return      `(yol, gercek_yas)` listesi.

    @details Rastgele örnekleme yaş dağılımını bozardı (UTKFace 20-30
             yaş ağırlıklıdır). Bu yüzden her kuşaktan eşit sayıda alınır;
             böylece yaşlı ve bebek uçları da temsil edilir.
    """
    hepsi = defaultdict(list)
    for yol in kok.iterdir():
        es = AD_DESENI.match(yol.name)
        if not es:
            continue
        yas = int(es.group(1))
        if not 0 <= yas <= 120:
            continue
        hepsi[_kusak(yas)].append((yol, yas))

    if not ornek:
        return [x for liste in hepsi.values() for x in liste]

    rastgele = random.Random(tohum)
    kusak_basi = max(1, ornek // len(hepsi))
    secim = []
    for kusak, liste in hepsi.items():
        rastgele.shuffle(liste)
        secim.extend(liste[:kusak_basi])
    rastgele.shuffle(secim)
    return secim


def main() -> int:
    """
    @brief Komut satırı girişi.
    @return Çıkış kodu.
    """
    ayr = argparse.ArgumentParser(description="US-6 yaş hatası ölçümü (UTKFace)")
    ayr.add_argument("klasor")
    ayr.add_argument("--ornek", type=int, default=2700,
                     help="Kuşaklara dengeli örneklem büyüklüğü (0 = tamamı)")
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

    gorseller = gorselleri_topla(kok, arg.ornek)
    if not gorseller:
        print("HATA: etiketli görsel bulunamadı", file=sys.stderr)
        return 2

    print(f"US-6 yaş hatası ölçümü — {len(gorseller)} yüz")
    print("  Model yükleniyor...")

    import numpy as np
    from PIL import Image
    from age_estimator import AgeEstimator

    tahminci = AgeEstimator()
    if not tahminci.available:
        print("HATA: yaş modeli yüklenemedi", file=sys.stderr)
        return 3
    print(f"  {tahminci.display_name} hazır.\n")

    kayitlar = []
    basla = time.perf_counter()
    for i, (yol, gercek) in enumerate(gorseller, 1):
        try:
            img = np.array(Image.open(yol).convert("RGB"))
            h, w = img.shape[:2]
            # Görsel zaten yüz kırpığı: tüm kareyi yüz kutusu olarak ver
            sonuc = tahminci.estimate(img, [{"box": [0, 0, w, h]}])
            if not sonuc:
                continue
            tahmin = sonuc[0]
            kayitlar.append({
                "dosya": yol.name,
                "gercek": gercek,
                "tahmin": int(tahmin["age"]),
                "pay": float(tahmin.get("margin", 0)),
                "kusak": _kusak(gercek),
            })
        except Exception as exc:
            print(f"    HATA {yol.name}: {exc}", file=sys.stderr)
        if i % 200 == 0 or i == len(gorseller):
            g = time.perf_counter() - basla
            print(f"    {i}/{len(gorseller)}  ({g:.0f} sn, {i / g:.1f} yüz/sn)")

    if not kayitlar:
        print("HATA: hiç ölçüm yok", file=sys.stderr)
        return 3

    hatalar = [abs(k["tahmin"] - k["gercek"]) for k in kayitlar]
    sapmalar = [k["tahmin"] - k["gercek"] for k in kayitlar]
    hatalar_sirali = sorted(hatalar)
    n = len(hatalar)

    print("\n" + "=" * 68)
    print("  US-6 YAŞ TAHMİNİ — UTKFace")
    print("=" * 68)
    print(f"  Ölçülen yüz            : {n}")
    print(f"  **Ortalama mutlak hata**: {sum(hatalar) / n:.2f} yıl")
    print(f"  Ortanca mutlak hata    : {hatalar_sirali[n // 2]:.1f} yıl")
    print(f"  Ortalama sapma (yanlılık): {sum(sapmalar) / n:+.2f} yıl "
          f"({'genç' if sum(sapmalar) < 0 else 'yaşlı'} tahmin eğilimi)")
    print(f"\n  Hata dağılımı:")
    for esik in (3, 5, 10, 15):
        k = sum(1 for h in hatalar if h <= esik)
        print(f"    ±{esik:>2} yıl içinde: {k:>5} ({100.0 * k / n:.1f}%)")

    print(f"\n  {'yaş kuşağı':<14}{'n':>6}{'ort. hata':>12}{'yanlılık':>12}"
          f"{'ort. tahmin':>14}")
    print("  " + "-" * 56)
    kusak_ozet = {}
    for alt, ust in KUSAKLAR:
        ad = f"{alt}-{ust}" if ust < 120 else f"{alt}+"
        grup = [k for k in kayitlar if k["kusak"] == ad]
        if not grup:
            continue
        gh = [abs(k["tahmin"] - k["gercek"]) for k in grup]
        gs = [k["tahmin"] - k["gercek"] for k in grup]
        kusak_ozet[ad] = {"n": len(grup),
                          "mae": round(sum(gh) / len(gh), 2),
                          "yanlilik": round(sum(gs) / len(gs), 2)}
        print(f"  {ad:<14}{len(grup):>6}{sum(gh) / len(gh):>11.2f}y"
              f"{sum(gs) / len(gs):>+11.2f}y"
              f"{sum(k['tahmin'] for k in grup) / len(grup):>13.1f}")

    sure = time.perf_counter() - basla
    print(f"\n  Süre: {sure:.0f} sn ({n / sure:.1f} yüz/sn)")

    if json_hedefi:
        hedef = json_hedefi
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_text(json.dumps(
            {"n": n, "mae": round(sum(hatalar) / n, 2),
             "ortanca": hatalar_sirali[n // 2],
             "yanlilik": round(sum(sapmalar) / n, 2),
             "kusaklar": kusak_ozet, "kayitlar": kayitlar},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Ham sonuçlar: {hedef}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
