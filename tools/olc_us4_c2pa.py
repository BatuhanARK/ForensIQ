"""
@file tools/olc_us4_c2pa.py
@brief M-5: US-4 (dosya künyesinden AI etiketi) — gerçek C2PA manifestleri.

@details
  `metadata_inspector.py` C2PA manifestlerini **CBOR baytlarını tarayarak**
  okur; gerçek bir ayrıştırıcı değildir. Şimdiye kadar yalnızca kendi
  ürettiğimiz görsellerde denendi. Bu betik, C2PA'nın resmî test
  dosyalarıyla — Adobe, Nikon ve Truepic'in ürettiği **gerçek
  manifestlerle** — ne yaptığını ölçer.

  **Yer gerçeği hazır:** her görselin yanında resmî C2PA Tool'un ürettiği
  `manifests/<ad>/manifest_store.json` bulunur. Karşılaştırılan alanlar:

  | Yer gerçeği | Bizim karşılığımız |
  |---|---|
  | manifest dosyasının varlığı | `c2pa.present` |
  | `claim_generator` | `c2pa.software` |
  | `c2pa.actions` doğrulaması | `c2pa.actions` |

  **Beklenti ayarı:** Setteki `E-sig-`, `E-dat-`, `E-uri-`, `X` kodlu
  dosyalar **doğrulayıcı** davranışını sınar (bozuk imza, karma
  uyuşmazlığı). Biz imza doğrulamıyoruz — bu bilinen sınır EK-G.5'te
  yazılı. Bu yüzden onlarda beklenen davranış "reddetmek" değil,
  **çökmeden okumak**tır.

  Kullanım:
  @code
      python tools/olc_us4_c2pa.py <public-testfiles klasoru> [--json CIKTI]
  @endcode

@author ImageForensics Team
@version 1.0.0
"""

import argparse
import json
import sys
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

## Hata vakası kodları (doğrulayıcı sınavı — bizden geçmesi beklenmez).
HATA_KODLARI = ("E-sig-", "E-dat-", "E-uri-", "E-clm-", "-X", "-XC")


def hata_vakasi_mi(ad: str) -> bool:
    """
    @brief Dosyanın kasıtlı bozuk bir test vakası olup olmadığını söyler.
    @param ad Dosya adı.
    @return   Hata vakasıysa True.
    """
    return any(k in ad for k in HATA_KODLARI) or "-X" in ad


def resmi_manifest(gorsel: Path):
    """
    @brief Görselin resmî C2PA Tool manifestini okur (yer gerçeği).

    @param gorsel Test görseli.
    @return       `(var_mi, claim_generator, eylemler)` demeti.
    """
    yol = gorsel.parent / "manifests" / gorsel.stem / "manifest_store.json"
    if not yol.exists():
        return False, None, []
    try:
        d = json.loads(yol.read_text(encoding="utf-8"))
    except Exception:
        return True, None, []

    aktif = d.get("active_manifest")
    m = (d.get("manifests") or {}).get(aktif) or {}
    uretici = m.get("claim_generator")
    eylemler = []
    for a in m.get("assertions", []):
        if a.get("label", "").startswith("c2pa.actions"):
            for e in (a.get("data") or {}).get("actions", []):
                ad = e.get("action", "")
                if ad:
                    eylemler.append(ad)
    return True, uretici, eylemler


def gorselleri_bul(kok: Path) -> list:
    """
    @brief Test görsellerini bulur (manifest klasöründeki küçük resimler hariç).
    @param kok `public-testfiles` klasörü.
    @return    Görsel yolları.
    """
    uzanti = (".jpg", ".jpeg", ".png", ".dng")
    return sorted(y for y in kok.rglob("*")
                  if y.suffix.lower() in uzanti and "manifests" not in y.parts)


def main() -> int:
    """
    @brief Komut satırı girişi.
    @return Çıkış kodu.
    """
    ayr = argparse.ArgumentParser(description="US-4 C2PA okuma ölçümü")
    ayr.add_argument("klasor")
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

    gorseller = gorselleri_bul(kok)
    if not gorseller:
        print("HATA: test görseli bulunamadı", file=sys.stderr)
        return 2

    from metadata_inspector import MetadataInspector
    inceleyici = MetadataInspector()

    print(f"US-4 C2PA okuma ölçümü — {len(gorseller)} resmî test dosyası\n")

    kayitlar = []
    cokme = 0
    for yol in gorseller:
        gercek_var, gercek_uretici, gercek_eylem = resmi_manifest(yol)
        kayit = {"dosya": yol.name, "bicim": yol.suffix.lower().lstrip("."),
                 "hata_vakasi": hata_vakasi_mi(yol.name),
                 "gercek_c2pa": gercek_var,
                 "gercek_uretici": gercek_uretici,
                 "gercek_eylemler": gercek_eylem}
        try:
            r = inceleyici.inspect(yol.read_bytes())
            c2pa = r.get("c2pa") or {}
            kayit.update({
                "bizim_c2pa": bool(c2pa.get("present")),
                "bizim_yazilim": c2pa.get("software") or [],
                "bizim_eylemler": c2pa.get("actions") or [],
                "verdict": r.get("verdict", ""),
                "coktu": False,
            })
        except Exception as exc:
            cokme += 1
            kayit.update({"coktu": True, "hata": str(exc)[:120]})
            print(f"  ⛔ ÇÖKTÜ: {yol.name} — {exc}", file=sys.stderr)
        kayitlar.append(kayit)

    gecerli = [k for k in kayitlar if not k["coktu"]]

    # --- 1) Çökmeme ---
    print("=" * 72)
    print("  1) DAYANIKLILIK")
    print("=" * 72)
    print(f"  Okunan dosya            : {len(kayitlar)}")
    print(f"  Çöken                   : {cokme}" +
          ("  ✅" if cokme == 0 else "  ⛔"))
    hv = [k for k in kayitlar if k["hata_vakasi"]]
    print(f"  Kasıtlı bozuk test vakası: {len(hv)} "
          f"(çöken: {sum(1 for k in hv if k['coktu'])})")

    # --- 2) C2PA varlığı tespiti ---
    print("\n" + "=" * 72)
    print("  2) C2PA VARLIĞI TESPİTİ")
    print("=" * 72)
    dp = sum(1 for k in gecerli if k["gercek_c2pa"] and k["bizim_c2pa"])
    yn = sum(1 for k in gecerli if k["gercek_c2pa"] and not k["bizim_c2pa"])
    dn = sum(1 for k in gecerli if not k["gercek_c2pa"] and not k["bizim_c2pa"])
    yp = sum(1 for k in gecerli if not k["gercek_c2pa"] and k["bizim_c2pa"])
    print(f"  C2PA olan ve bulunan    : {dp}")
    print(f"  C2PA olan ama KAÇIRILAN : {yn}")
    print(f"  C2PA olmayan, doğru     : {dn}")
    print(f"  C2PA olmayan, YANLIŞ    : {yp}")
    if dp + yn:
        print(f"  **Yakalama oranı**      : %{100.0 * dp / (dp + yn):.1f}")

    # --- 3) Yazılım (claim_generator) çıkarımı ---
    print("\n" + "=" * 72)
    print("  3) ÜRETİCİ YAZILIM ÇIKARIMI")
    print("=" * 72)
    karsilastirilabilir = [k for k in gecerli if k["gercek_uretici"]]
    isabet = kismi = kacirilan = 0
    for k in karsilastirilabilir:
        gercek = (k["gercek_uretici"] or "").lower()
        bizim = " ".join(k["bizim_yazilim"]).lower()
        if not bizim:
            kacirilan += 1
        elif any(p and p in gercek for p in bizim.split()):
            isabet += 1
        else:
            kismi += 1
    print(f"  Karşılaştırılabilir     : {len(karsilastirilabilir)}")
    print(f"  Resmî adla örtüşen      : {isabet}")
    print(f"  Okundu ama örtüşmeyen   : {kismi}")
    print(f"  Hiç okunamayan          : {kacirilan}")

    print("\n  Örnekler (resmî ↔ bizim):")
    for k in karsilastirilabilir[:10]:
        print(f"    {k['dosya'][:30]:<32}{(k['gercek_uretici'] or '')[:30]:<32}"
              f"{', '.join(k['bizim_yazilim'])[:28]}")

    # --- 4) Eylem çıkarımı ---
    print("\n" + "=" * 72)
    print("  4) EYLEM (actions) ÇIKARIMI")
    print("=" * 72)
    ey = [k for k in gecerli if k["gercek_eylemler"]]
    tam = eksik = hic = 0
    for k in ey:
        gercek = {e.split(".")[-1] for e in k["gercek_eylemler"]}
        bizim = set(k["bizim_eylemler"])
        if not bizim:
            hic += 1
        elif bizim & gercek:
            tam += 1
        else:
            eksik += 1
    print(f"  Eylem taşıyan dosya     : {len(ey)}")
    print(f"  En az bir eylem örtüştü : {tam}")
    print(f"  Okundu ama örtüşmedi    : {eksik}")
    print(f"  Hiç eylem okunamadı     : {hic}")

    # --- 5) Tedarikçi bazında ---
    print("\n" + "=" * 72)
    print("  5) TEDARİKÇİ BAZINDA C2PA TESPİTİ")
    print("=" * 72)
    tedarikci = {}
    for k in gecerli:
        ad = k["dosya"].split("-")[0]
        d = tedarikci.setdefault(ad, {"var": 0, "bulundu": 0})
        if k["gercek_c2pa"]:
            d["var"] += 1
            d["bulundu"] += int(k["bizim_c2pa"])
    for ad, d in sorted(tedarikci.items()):
        if d["var"]:
            print(f"  {ad:<12}{d['bulundu']:>3}/{d['var']:<4} "
                  f"(%{100.0 * d['bulundu'] / d['var']:.0f})")

    if json_hedefi:
        hedef = json_hedefi
        hedef.parent.mkdir(parents=True, exist_ok=True)
        hedef.write_text(json.dumps(
            {"dosya_sayisi": len(kayitlar), "cokme": cokme,
             "varlik": {"dp": dp, "yn": yn, "dn": dn, "yp": yp},
             "uretici": {"isabet": isabet, "kismi": kismi,
                         "kacirilan": kacirilan},
             "kayitlar": kayitlar},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  Ham sonuçlar: {hedef}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
