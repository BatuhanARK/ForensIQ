"""
@file tools/olc_us5_kisi.py
@brief M-6: US-5 (kişi sayısı tespiti) doğruluğunu COCO val2017 ile ölçer.

@details
  Kişi sayımı şimdiye kadar **9 görselde** doğrulandı (9/9 tam isabet).
  COCO val2017, 5.000 görselde kişi kutularını etiketler ve hazır bir
  yer gerçeği sunar.

  > 🔴 **Bu dedektörün kendi sahası.** Gövde dedektörümüz torchvision'ın
  > **COCO train2017 ile eğitilmiş** Faster R-CNN'idir. val2017 ayrık bir
  > kümedir (yöntemsel olarak meşru) ama **mümkün olan en kolay test**tir;
  > gerçek dünyada sayı daha kötü olur. Ölçülen şey modelin kendisi değil,
  > **bizim boru hattımızdır**: 0,70 skor eşiği, mükerrer kutu elemesi,
  > "gövde dışındaki yüz = ek kişi" kuralı.

  **Yer gerçeği inceliği:** COCO çok küçük ve örtülü kişileri de etiketler;
  bizim dedektörümüz `MIN_BOX_AREA_RATIO` ile küçükleri **bilerek** eler.
  Bu yüzden iki ölçüm birlikte raporlanır:
  - *ham*     : COCO'nun tüm kişi kutuları
  - *görünür* : alan oranı eşiğimizin üstündeki kutular

  `iscrowd=1` bölgeleri tek tek sayılamadığı için bu görseller ayrılır.

  Kullanım:
  @code
      python tools/olc_us5_kisi.py <coco_klasoru> [--ornek N] [--json CIKTI]
  @endcode

@author ImageForensics Team
@version 1.0.0
"""

import argparse
import json
import random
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

## Rapor kümeleri: gerçek kişi sayısına göre.
KOVALAR = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 1000)]


def _kova(n: int) -> str:
    """
    @brief Kişi sayısını rapor kümesine yerleştirir.
    @param n Gerçek kişi sayısı.
    @return  "3-5" gibi etiket.
    """
    for alt, ust in KOVALAR:
        if alt <= n <= ust:
            return f"{alt}" if alt == ust else (f"{alt}+" if ust > 999 else f"{alt}-{ust}")
    return "?"


def yer_gercegi(kok: Path):
    """
    @brief COCO etiketlerinden görsel başına kişi sayısını çıkarır.

    @param kok COCO klasörü (`acilmis` altı).
    @return    `{dosya_adi: {"ham": n, "gorunur": n, "kalabalik": bool}}`

    @details `gorunur`, alan oranı `MIN_BOX_AREA_RATIO`'nun üstünde kalan
             kutuların sayısıdır — dedektörümüzün bilerek elediği küçük
             kişileri dışarıda bırakır, böylece karşılaştırma adil olur.
    """
    from person_detector import MIN_BOX_AREA_RATIO

    yol = kok / "annotations" / "instances_val2017.json"
    d = json.loads(yol.read_text(encoding="utf-8"))
    boyut = {g["id"]: (g["width"], g["height"], g["file_name"])
             for g in d["images"]}

    sayim = defaultdict(lambda: {"ham": 0, "gorunur": 0, "kalabalik": False})
    for a in d["annotations"]:
        if a.get("category_id") != 1:          # 1 = person
            continue
        gid = a["image_id"]
        if gid not in boyut:
            continue
        w, h, ad = boyut[gid]
        kayit = sayim[ad]
        if a.get("iscrowd"):
            kayit["kalabalik"] = True
            continue
        kayit["ham"] += 1
        _, _, gw, gh = a["bbox"]
        if (gw * gh) / max(w * h, 1) >= MIN_BOX_AREA_RATIO:
            kayit["gorunur"] += 1

    # Hiç kişi içermeyen görseller de ölçüme girer (0 beklenir)
    for _, (_, _, ad) in boyut.items():
        sayim.setdefault(ad, {"ham": 0, "gorunur": 0, "kalabalik": False})
    return dict(sayim)


def ornekle(sayim: dict, ornek: int, tohum: int = 42) -> list:
    """
    @brief Kişi sayısı kümelerine **dengeli** örneklem seçer.

    @param sayim  `yer_gercegi()` çıktısı.
    @param ornek  Hedef örneklem büyüklüğü (0 = tamamı).
    @param tohum  Rastgelelik tohumu.
    @return       Dosya adları listesi.

    @details Rastgele örnekleme dağılımı bozardı: COCO görsellerinin
             çoğunda 0 veya 1 kişi var. Kalabalık sahneleri de temsil
             etmek için her kümeden eşit sayıda alınır.
    """
    kalabaliksiz = {ad: v for ad, v in sayim.items() if not v["kalabalik"]}
    if not ornek:
        return sorted(kalabaliksiz)

    gruplar = defaultdict(list)
    for ad, v in kalabaliksiz.items():
        gruplar[_kova(v["gorunur"])].append(ad)

    rastgele = random.Random(tohum)
    kova_basi = max(1, ornek // max(len(gruplar), 1))
    secim = []
    for _, adlar in gruplar.items():
        rastgele.shuffle(adlar)
        secim.extend(adlar[:kova_basi])
    rastgele.shuffle(secim)
    return secim


def _ozet(kayitlar: list, alan: str) -> dict:
    """
    @brief Sayım doğruluğunu hesaplar.
    @param kayitlar Ölçüm kayıtları.
    @param alan     "ham" veya "gorunur".
    @return         Oran sözlüğü.
    """
    if not kayitlar:
        return {}
    tam = sum(1 for k in kayitlar if k["tahmin"] == k[alan])
    hata = [abs(k["tahmin"] - k[alan]) for k in kayitlar]
    sapma = [k["tahmin"] - k[alan] for k in kayitlar]
    bir_tolerans = sum(1 for h in hata if h <= 1)
    return {
        "n": len(kayitlar),
        "tam_isabet": round(100.0 * tam / len(kayitlar), 1),
        "pm1": round(100.0 * bir_tolerans / len(kayitlar), 1),
        "mae": round(sum(hata) / len(hata), 2),
        "yanlilik": round(sum(sapma) / len(sapma), 2),
    }


def main() -> int:
    """
    @brief Komut satırı girişi.
    @return Çıkış kodu.
    """
    ayr = argparse.ArgumentParser(description="US-5 kişi sayımı ölçümü (COCO)")
    ayr.add_argument("klasor", help="COCO acilmis klasörü")
    ayr.add_argument("--ornek", type=int, default=600)
    ayr.add_argument("--json", default=None)
    arg = ayr.parse_args()

    # Komut satırından gelen yollar ölçümden ÖNCE doğrulanır: hatalı bir
    # --json yüzünden saatler süren bir ölçüm sonunda kaybedilmesin.
    try:
        kok = veri_koku(arg.klasor, "val2017")
        json_hedefi = cikti_yolu(arg.json) if arg.json else None
    except ValueError as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2

    print("US-5 kişi sayımı ölçümü — COCO val2017")
    print("  Etiketler okunuyor...")
    sayim = yer_gercegi(kok)
    secim = ornekle(sayim, arg.ornek)
    print(f"  {len(secim)} görsel seçildi "
          f"({len(sayim)} etiketliden, kalabalık bölgeli olanlar hariç)")
    print("  Model yükleniyor...")

    import numpy as np
    from PIL import Image
    from person_detector import PersonDetector

    dedektor = PersonDetector()
    if not dedektor.available:
        print("HATA: kişi dedektörü yüklenemedi", file=sys.stderr)
        return 3
    print(f"  {dedektor.body_name} hazır.\n")

    kayitlar = []
    basla = time.perf_counter()
    for i, ad in enumerate(secim, 1):
        try:
            img = np.array(Image.open(kok / "val2017" / ad).convert("RGB"))
            r = dedektor.detect(img)
            kayitlar.append({
                "dosya": ad,
                "ham": sayim[ad]["ham"],
                "gorunur": sayim[ad]["gorunur"],
                "tahmin": int(r.get("person_count", 0)),
                "govde": len(r.get("bodies", []) or []),
                "yuz": len(r.get("faces", []) or []),
            })
        except Exception as exc:
            print(f"    HATA {ad}: {exc}", file=sys.stderr)
        if i % 50 == 0 or i == len(secim):
            g = time.perf_counter() - basla
            print(f"    {i}/{len(secim)}  ({g:.0f} sn, {g / i:.2f} sn/görsel)")

    if not kayitlar:
        print("HATA: hiç ölçüm yok", file=sys.stderr)
        return 3

    print("\n" + "=" * 72)
    print("  US-5 KİŞİ SAYIMI — COCO val2017")
    print("=" * 72)
    for alan, baslik in (("gorunur", "GÖRÜNÜR kişiler (alan eşiğimizin üstü)"),
                         ("ham", "HAM sayım (COCO'nun tüm kutuları)")):
        o = _ozet(kayitlar, alan)
        print(f"\n  {baslik}")
        print(f"    Tam isabet      : %{o['tam_isabet']}")
        print(f"    ±1 tolerans     : %{o['pm1']}")
        print(f"    Ortalama hata   : {o['mae']} kişi")
        print(f"    Yanlılık        : {o['yanlilik']:+.2f} "
              f"({'eksik' if o['yanlilik'] < 0 else 'fazla'} sayma eğilimi)")

    print(f"\n  {'gerçek kişi':<14}{'n':>6}{'tam isabet':>13}{'ort. hata':>12}"
          f"{'yanlılık':>11}")
    print("  " + "-" * 56)
    kova_ozet = {}
    for alt, ust in KOVALAR:
        ad = f"{alt}" if alt == ust else (f"{alt}+" if ust > 999 else f"{alt}-{ust}")
        grup = [k for k in kayitlar if _kova(k["gorunur"]) == ad]
        if not grup:
            continue
        o = _ozet(grup, "gorunur")
        kova_ozet[ad] = o
        print(f"  {ad:<14}{o['n']:>6}{'%' + str(o['tam_isabet']):>13}"
              f"{o['mae']:>11.2f}{o['yanlilik']:>+11.2f}")

    sure = time.perf_counter() - basla
    print(f"\n  Süre: {sure:.0f} sn ({len(kayitlar) / sure:.2f} görsel/sn)")

    if json_hedefi:
        hedef = json_hedefi
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_text(json.dumps(
            {"gorunur": _ozet(kayitlar, "gorunur"),
             "ham": _ozet(kayitlar, "ham"),
             "kovalar": kova_ozet, "kayitlar": kayitlar},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Ham sonuçlar: {hedef}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
