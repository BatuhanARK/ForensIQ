"""
@file tools/olc_ortak.py
@brief Ölçüm araçlarının paylaştığı komut satırı yolu doğrulayıcıları.

@details
  `olc_*.py` ölçüm scriptleri iki yolu komut satırından alır: okunacak veri
  setinin klasörü ve `--json` ile yazılacak sonuç dosyası. İkisi de doğrudan
  dosya sistemi çağrılarına gidiyordu.

  SonarQube bunu **yol geçişi** (path traversal, CWE-22) olarak işaretledi ve
  haklıydı. Yazma tarafı gerçekten tehlikeliydi:

  @code
      hedef = Path(arg.json)
      hedef.parent.mkdir(parents=True, exist_ok=True)   # her yerde klasör açar
      hedef.write_text(...)                             # her şeyin üstüne yazar
  @endcode

  `--json ../../../Windows/System32/x.json` gibi bir argüman, scripti
  çalıştıran kullanıcının yazma yetkisi olan **herhangi bir yere** klasör
  açıp dosya yazabilirdi. Bir ölçüm scripti için bunun hiçbir meşru
  kullanımı yok.

  Buradaki iki doğrulayıcı bunu kapatır:

  | Fonksiyon | Yön | Kural |
  |---|---|---|
  | `cikti_yolu()` | yazma | Çözülmüş yol **proje kökünün içinde** olmalı |
  | `veri_koku()`  | okuma | `..` bileşeni yasak, klasör gerçekten var olmalı |

  Okuma tarafı proje köküne hapsedilmez; veri setleri bilerek projenin
  dışında (başka bir diskte) tutuluyor. Orada savunma, yolun normalleştirilip
  `..` ile yukarı tırmanmasının engellenmesidir.

@note Doğrulama başarısız olursa `ValueError` fırlatılır. Çağıran taraf bunu
      `main()` içinde, **ölçüme başlamadan önce** yakalar; böylece yanlış bir
      `--json` yüzünden saatlerce süren bir ölçüm sonunda kaybedilmez.

@author ImageForensics Team
@version 1.0.0
"""

from pathlib import Path

## Projenin kökü: bu dosya `tools/` içinde olduğu için bir üst dizin.
PROJE_KOKU = Path(__file__).resolve().parent.parent


def cikti_yolu(ham: str) -> Path:
    """
    @brief `--json` ile verilen yazma yolunu proje kökünün içine hapseder.

    @details Göreli yollar proje köküne göre çözülür; mutlak yollar olduğu
             gibi çözülür. Her iki durumda da sonuç proje kökünün altında
             değilse istek reddedilir. `..` bileşenleri `resolve()` ile
             normalleştirildiği için ayrıca elenmelerine gerek yoktur —
             tırmanma denemesi kökün dışına çıkar ve kontrole takılır.

    @param ham Komut satırından gelen ham yol metni.
    @return    Proje kökünün altında olduğu doğrulanmış mutlak yol.
    @throws ValueError Yol kökün dışındaysa ya da kökün kendisiyse.
    """
    aday = Path(ham)
    if not aday.is_absolute():
        aday = PROJE_KOKU / aday
    cozulmus = aday.resolve()

    if cozulmus == PROJE_KOKU:
        raise ValueError("çıktı yolu bir dosya olmalı, klasör değil")
    if not cozulmus.is_relative_to(PROJE_KOKU):
        raise ValueError(
            f"çıktı yolu proje kökünün dışında: {cozulmus}\n"
            f"       izin verilen kök: {PROJE_KOKU}")
    return cozulmus


def veri_koku(ham: str, alt: str = "") -> Path:
    """
    @brief Okunacak veri seti klasörünü doğrular.

    @details Veri setleri projenin dışında tutulduğu için burada köke hapsetme
             yapılamaz. Bunun yerine yol normalleştirilir ve `..` ile yukarı
             tırmanan girdiler reddedilir.

    @param ham Komut satırından gelen ham klasör yolu.
    @param alt Varlığı ayrıca şart koşulan alt klasör (örn. COCO için
               `"val2017"`); boşsa kökün kendisi sınanır.
    @return    Var olduğu doğrulanmış mutlak klasör yolu.
    @throws ValueError Yol `..` içeriyorsa ya da klasör yoksa.
    """
    if ".." in Path(ham).parts:
        raise ValueError("veri seti yolu '..' bileşeni içeremez")

    kok = Path(ham).resolve()
    gereken = kok / alt if alt else kok
    if not gereken.is_dir():
        raise ValueError(f"klasör yok: {gereken}")
    return kok
