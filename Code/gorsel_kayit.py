"""
gorsel_kayit.py - Projenin ortak modülü

Bu dosyadaki fonksiyonları bütün notebook'lar kullanır:
    oku()              : görüntüyü okur, kontrol eder, boyutu 500x500'e sabitler
    kaydet()           : işlenmiş görüntüyü Kategori/Yöntem/Bölüm/Sınıf klasörüne kaydeder
    goruntu_listesi()  : bütün görselleri train / validation / test olarak listeler
    toplu_isle()       : bir işlemi listedeki bütün görsellere uygulayıp kaydeder

Klasör yapısı:
    Output/<Kategori>/<Yöntem>/<Bölüm>/<Sınıf>/<dosya>_<Yöntem>.png
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1) YOLLAR
# ---------------------------------------------------------------------------
# Proje klasörü bu dosyanın bir üstü: ~/Güneş_Paneli
# (Bu dosya ~/Güneş_Paneli/Code/ içinde durduğu sürece yolu elle yazmaya gerek yok.)
PROJE = Path(__file__).resolve().parent.parent
VERI = PROJE / "Veri" / "Resized unprocessed images"
ANA_CIKTI = PROJE / "Output"
SONUCLAR = PROJE / "Results"

# Hazır işlenmiş referans görseller projeye kopyalanmadı, orijinal veri setinden okunur
# (sadece histogram karşılaştırmasında kullanılacak)
REFERANS = Path.home() / "Documents" / "Gunes-panel-Dataset" / "Resized preprocessed images"

BOYUT = 500                      # bütün görseller 500x500 olacak
VALIDATION_TARIHI = "20240705"   # Training data içindeki 5 Temmuz çekimleri = validation

# Kategoriler: yazım hatası olmasın diye sabit isimler
KATEGORILER = {
    "renk": "Renk_Uzayi",
    "histogram": "Histogram",
    "filtre": "Filtreleme",
    "kenar": "Kenar_Tespiti",
    "maske": "Maskeleme",
    "morfoloji": "Morfoloji",
    "frekans": "Frekans",
}


# ---------------------------------------------------------------------------
# 2) OKUMA
# ---------------------------------------------------------------------------
def oku(kaynak_yol):
    """Görüntüyü okur. Okunamazsa anlaşılır hata verir.
    Boyutu 500x500 değilse 500x500'e getirir (veri setinde bir tane 500x501 var)."""
    img = cv2.imread(str(kaynak_yol))
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {kaynak_yol}")
    if img.shape[:2] != (BOYUT, BOYUT):
        img = cv2.resize(img, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------------------
# 3) KAYDETME
# ---------------------------------------------------------------------------
def kaydedilebilir_yap(goruntu):
    """İşlem sonucunu PNG'ye yazılabilir uint8 görüntüye çevirir.
    - bool maske (True/False)     -> 0 / 255
    - float veya negatif değerler -> mutlak değer, 0-255 aralığına normalize
      (Sobel, Laplacian gibi kenar sonuçları için gerekli)
    - uint8                       -> olduğu gibi"""
    if goruntu.dtype == bool:
        return goruntu.astype(np.uint8) * 255
    if goruntu.dtype == np.uint8:
        return goruntu
    g = np.abs(goruntu.astype(np.float32))
    return cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def kaydet(goruntu, kategori, yontem, kaynak_yol):
    """İşlenmiş görüntüyü kaydeder, kaydedilen dosyanın yolunu döndürür.
    goruntu    : işlenmiş görüntü
    kategori   : "renk", "histogram", "filtre", "kenar", "maske", "morfoloji", "frekans"
    yontem     : yöntem adı, örn. "Laplacian", "CLAHE_2_8", "Canny_50_150"
    kaynak_yol : orijinal görüntünün yolu (bölüm, sınıf ve dosya adı buradan alınır)"""
    if kategori not in KATEGORILER:
        raise ValueError(f"Bilinmeyen kategori: {kategori}. Seçenekler: {list(KATEGORILER)}")

    kaynak_yol = Path(kaynak_yol)
    sinif = kaynak_yol.parent.name            # Clean / Dirty
    bolum = kaynak_yol.parent.parent.name     # Training data / Testing data

    klasor = ANA_CIKTI / KATEGORILER[kategori] / yontem / bolum / sinif
    os.makedirs(klasor, exist_ok=True)

    hedef = klasor / f"{kaynak_yol.stem}_{yontem}.png"
    if not cv2.imwrite(str(hedef), kaydedilebilir_yap(goruntu)):
        raise IOError(f"Kaydedilemedi: {hedef}")
    return hedef


# ---------------------------------------------------------------------------
# 4) GÖRÜNTÜ LİSTESİ VE BÖLME
# ---------------------------------------------------------------------------
def goruntu_listesi():
    """Training ve Testing klasörlerindeki bütün görselleri tablo olarak döndürür.
    Sütunlar: yol, dosya, bolum, sinif, etiket (0=Clean, 1=Dirty), tarih, kume
    kume: 'train' | 'validation' | 'test'
      - Testing data          -> test
      - Training data, 5 Temmuz -> validation
      - Training data, diğer    -> train
    Case study klasörleri listeye alınmaz."""
    satirlar = []
    for bolum in ["Training data", "Testing data"]:
        for sinif in ["Clean", "Dirty"]:
            for yol in sorted((VERI / bolum / sinif).glob("*.jpg")):
                tarih = yol.stem[4:12]          # IMG_20240607_075313 -> 20240607
                if bolum == "Testing data":
                    kume = "test"
                elif tarih == VALIDATION_TARIHI:
                    kume = "validation"
                else:
                    kume = "train"
                satirlar.append({
                    "yol": str(yol),
                    "dosya": yol.name,
                    "bolum": bolum,
                    "sinif": sinif,
                    "etiket": 0 if sinif == "Clean" else 1,
                    "tarih": tarih,
                    "kume": kume,
                })
    return pd.DataFrame(satirlar)


# ---------------------------------------------------------------------------
# 5) TOPLU İŞLEME
# ---------------------------------------------------------------------------
def toplu_isle(islem, kategori, yontem, liste=None):
    """Bir işlemi bütün görsellere uygulayıp kaydeder.
    islem   : görüntü alıp işlenmiş görüntü döndüren fonksiyon
              örn. lambda img: cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F)
    liste   : goruntu_listesi() tablosu ya da bir kısmı (verilmezse hepsi)
    Kaydedilen dosya sayısını döndürür."""
    if liste is None:
        liste = goruntu_listesi()
    for i, yol in enumerate(liste["yol"], 1):
        kaydet(islem(oku(yol)), kategori, yontem, yol)
        if i % 100 == 0 or i == len(liste):
            print(f"{yontem}: {i}/{len(liste)}")
    return len(liste)
