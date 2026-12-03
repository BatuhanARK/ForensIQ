"""
@file tools/olc_us3_ozgulluk.py
@brief M-4: US-3 (AI tespiti) **özgüllüğünü** gerçek fotoğraflarda ölçer.

@details
  Özgüllük = gerçek bir görsele "gerçek" deme oranı. Projenin bilinen en
  zayıf tarafı budur ve şimdiye kadar **yalnızca 17 görselde** ölçülmüştü
  (%76, 4 yanlış pozitif). 17 görsellik bir ölçümün güven aralığı çok
  geniştir; gerçek değer %55 de olabilir %90 da.

  CoMoFoD veri setindeki `NNN_O` dosyaları **sahteciliği olmayan gerçek
  fotoğraflardır** ve AI üretimi değildir. Dolayısıyla hazır bir özgüllük
  test seti sunarlar: 200 görsel.

  **Bilinen sınır:** CoMoFoD fotoğrafları sıradan sahnelerdir (bina, doğa,
  nesne). Bizim bilinen 4 yanlış pozitifimiz rötuşlanmış stüdyo portreleri
  ve bir vektör illüstrasyondu. Yani bu ölçüm **zor vakaları sınamaz**;
  "sıradan fotoğraflarda ne kadar yanılıyoruz" sorusunu yanıtlar.

  Karar, ürünün kendi yolundan (`run_full_analysis`) alınır; kopyala-yapıştır
  algoritmaları boş liste verilerek atlanır (yavaş ve bu ölçümle ilgisiz).

  Kullanım:
  @code
      python tools/olc_us3_ozgulluk.py <klasor> [--limit N] [--json CIKTI]
  @endcode

@author ImageForensics Team
@version 1.0.0
"""

import argparse
import json
import sys
import time
from collections import Counter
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


def main() -> int:
    """
    @brief Komut satırı girişi.
    @return Çıkış kodu.
    """
    ayr = argparse.ArgumentParser(
        description="US-3 özgüllük ölçümü (gerçek fotoğraflarda)")
    ayr.add_argument("klasor", help="CoMoFoD klasörü")
    ayr.add_argument("--limit", type=int, default=0)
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

    # Yalnızca ham özgün görseller: NNN_O.png (son-işlem görmüşler hariç)
    gorseller = sorted(y for y in kok.glob("*_O.png"))
    if arg.limit:
        gorseller = gorseller[:arg.limit]
    if not gorseller:
        print("HATA: özgün görsel bulunamadı (NNN_O.png)", file=sys.stderr)
        return 2

    print(f"US-3 özgüllük ölçümü — {len(gorseller)} gerçek fotoğraf")
    print("  Modeller yükleniyor (ilk açılış ~50 sn)...")

    import numpy as np
    from PIL import Image
    from forensics_engine import ForensicsEngine

    motor = ForensicsEngine()
    print("  Hazır.\n")

    kayitlar = []
    basla = time.perf_counter()
    for i, yol in enumerate(gorseller, 1):
        try:
            ham = yol.read_bytes()
            # Ürünle aynı okuma yolu: PIL -> RGB
            img_np = np.array(Image.open(yol).convert("RGB"))
            # Kopyala-yapıştır algoritmaları atlanır (bu ölçümle ilgisiz, yavaş)
            r = motor.run_full_analysis(img_np, ham, [])
            kayitlar.append({
                "dosya": yol.name,
                "ai_generated": bool(r.get("ai_generated")),
                "ai_confidence": float(r.get("ai_confidence", 0.0)),
                "verdict": r.get("ai_verdict_label", ""),
                "medium": (r.get("medium_report") or {}).get("medium_label", ""),
                "medium_guvenli": bool((r.get("medium_report") or {}).get("confident")),
            })
        except Exception as exc:
            print(f"    HATA {yol.name}: {exc}", file=sys.stderr)
            kayitlar.append({"dosya": yol.name, "hata": str(exc)})

        if i % 20 == 0 or i == len(gorseller):
            g = time.perf_counter() - basla
            print(f"    {i}/{len(gorseller)}  ({g:.0f} sn, {g / i:.2f} sn/görsel)")

    gecerli = [k for k in kayitlar if "hata" not in k]
    hatali = len(kayitlar) - len(gecerli)
    if not gecerli:
        print("HATA: hiç geçerli ölçüm yok", file=sys.stderr)
        return 3

    yanlis = [k for k in gecerli if k["ai_generated"]]
    ozgulluk = 100.0 * (len(gecerli) - len(yanlis)) / len(gecerli)

    print("\n" + "=" * 70)
    print("  US-3 ÖZGÜLLÜK — gerçek fotoğraflar")
    print("=" * 70)
    print(f"  Ölçülen görsel        : {len(gecerli)}" +
          (f"  ({hatali} hata)" if hatali else ""))
    print(f"  'AI üretimi' denen    : {len(yanlis)}  (yanlış pozitif)")
    print(f"  **ÖZGÜLLÜK**          : %{ozgulluk:.1f}")

    skorlar = [k["ai_confidence"] for k in gecerli]
    skorlar.sort()
    print(f"\n  AI güven skoru dağılımı:")
    print(f"    ortalama {sum(skorlar) / len(skorlar):.1f}   "
          f"ortanca {skorlar[len(skorlar) // 2]:.1f}   "
          f"en düşük {skorlar[0]:.1f}   en yüksek {skorlar[-1]:.1f}")
    for esik in (50, 60, 70, 80, 90):
        n = sum(1 for s in skorlar if s > esik)
        print(f"    %{esik} üstü: {n:>3} görsel ({100.0 * n / len(skorlar):.1f}%)")

    print(f"\n  Medium sınıflandırması:")
    for ad, n in Counter(k["medium"] for k in gecerli).most_common():
        print(f"    {ad or '(yok)':<28}{n:>4}")

    if yanlis:
        print(f"\n  En yüksek skorlu yanlış pozitifler:")
        for k in sorted(yanlis, key=lambda x: -x["ai_confidence"])[:10]:
            print(f"    {k['dosya']:<16}%{k['ai_confidence']:>6.1f}  "
                  f"{k['medium']:<22}{k['verdict'][:34]}")

    if json_hedefi:
        hedef = json_hedefi
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_text(json.dumps(
            {"ozgulluk": round(ozgulluk, 1), "n": len(gecerli),
             "yanlis_pozitif": len(yanlis), "kayitlar": kayitlar},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  Ham sonuçlar: {hedef}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
