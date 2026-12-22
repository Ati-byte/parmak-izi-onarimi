import os
import sys
import glob
import time

import cv2
import numpy as np
import matplotlib.pyplot as plt

import onarim as o

VERI_KLASORU = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "FVC2004", "DB2_B")
SONUC_KLASORU = "sonuclar"
GORUNTU_SAYISI = 12

os.makedirs(SONUC_KLASORU, exist_ok=True)

yollar = sorted(glob.glob(os.path.join(VERI_KLASORU, "*.tif")))
if not yollar:
    print("Görüntü bulunamadı:", VERI_KLASORU)
    print("FVC2004 DB2_B.zip dosyasını data/FVC2004/DB2_B klasörüne açın")
    sys.exit(1)
# her parmağın 8 baskısı arka arkaya geliyor, aralıklı seçince farklı parmaklar geliyor
adim = max(1, len(yollar) // GORUNTU_SAYISI)
yollar = yollar[::adim][:GORUNTU_SAYISI]
print(len(yollar), "görüntü ile çalışılıyor")

temizler = [o.goruntu_oku(y) for y in yollar]
bozuklar = [o.gurultu_ekle(img, tohum=i) for i, img in enumerate(temizler)]
referanslar = [o.referans_ikili(img) for img in temizler]


def ortalama(filtre, closing):
    sonuclar = []
    for bozuk, ref in zip(bozuklar, referanslar):
        onarilmis = o.hat(bozuk, filtre, closing)["onarilmis"]
        sonuclar.append(o.olc(onarilmis, ref))
    return np.mean(sonuclar, axis=0)


def tablo_yaz(dosya, baslik, satirlar):
    with open(os.path.join(SONUC_KLASORU, dosya), "w", encoding="utf-8") as f:
        f.write(baslik + ",Hatalı piksel (%),Bileşen sayısı\n")
        for ad, (hata, bilesen) in satirlar:
            f.write(f"{ad},{hata:.1f},{bilesen:.1f}\n")
    print()
    print(f"{baslik:<22}{'Hata %':>8}{'Bileşen':>10}")
    for ad, (hata, bilesen) in satirlar:
        print(f"{ad:<22}{hata:>8.1f}{bilesen:>10.1f}")


# hiç onarım yapmadan sadece eşiklesek ne çıkıyor, ona da bakıyoruz
onarimsiz = []
for bozuk, ref in zip(bozuklar, referanslar):
    ikili = o.ikili_yap(bozuk)
    onarimsiz.append(o.olc(ikili, ref))
onarimsiz = np.mean(onarimsiz, axis=0)
ref_bilesen = np.mean([o.bilesen_sayisi(r) for r in referanslar])
print(f"\nOnarımsız: hatalı piksel %{onarimsiz[0]:.1f}, bileşen {onarimsiz[1]:.1f}")
print(f"Referans görüntülerin ortalama bileşen sayısı: {ref_bilesen:.1f}")

# closing'de hangi boyut daha iyi
tablo1 = [(f"{k} x {k}", ortalama("median", k)) for k in (3, 5, 7)]
tablo_yaz("tablo1_closing.csv", "Closing çekirdeği", tablo1)

# aynı işlemleri üç farklı filtreyle deniyoruz
tablo2 = []
for ad, filtre in (("Median (3 x 3)", "median"), ("Uyarlanabilir median", "uyarlanabilir"), ("Gauss (3 x 3)", "gauss")):
    tablo2.append((ad, ortalama(filtre, 3)))
tablo_yaz("tablo2_filtre.csv", "Filtre", tablo2)

# eşiklemede her yöntemi kendi referansıyla karşılaştırıyoruz
tablo3 = []
for ad, esikleme, esitle in (("Tek eşik", "global", False),
                             ("Tek eşik + eşitleme", "global", True),
                             ("Blok Otsu", "blok", False),
                             ("Blok Otsu + eşitleme", "blok", True)):
    sonuclar = []
    for temiz, bozuk in zip(temizler, bozuklar):
        ref = o.referans_ikili(temiz, esikleme, esitle)
        onarilmis = o.hat(bozuk, "median", 3, esikleme, esitle)["onarilmis"]
        sonuclar.append(o.olc(onarilmis, ref))
    tablo3.append((ad, np.mean(sonuclar, axis=0)))
tablo_yaz("tablo3_esikleme.csv", "Eşikleme", tablo3)

# parça sayısı artıyorsa iskelet çizgileri koparıyor demektir
morf_bilesen, zs_bilesen, morf_sure, zs_sure = [], [], [], []
for bozuk in bozuklar:
    onarilmis = o.hat(bozuk)["onarilmis"]

    t = time.time()
    morf = o.morfolojik_iskelet(onarilmis)
    morf_sure.append(time.time() - t)

    t = time.time()
    zs = o.zhang_suen_iskelet(onarilmis)
    zs_sure.append(time.time() - t)

    morf_bilesen.append(o.bilesen_sayisi(morf))
    zs_bilesen.append(o.bilesen_sayisi(zs))

print("\nİskelet           Bileşen   Süre (ms)")
print(f"Morfolojik        {np.mean(morf_bilesen):>7.1f}   {np.mean(morf_sure) * 1000:>8.1f}")
print(f"Zhang-Suen        {np.mean(zs_bilesen):>7.1f}   {np.mean(zs_sure) * 1000:>8.1f}")
with open(os.path.join(SONUC_KLASORU, "tablo4_iskelet.csv"), "w", encoding="utf-8") as f:
    f.write("Yöntem,Bileşen sayısı,Süre (ms)\n")
    f.write(f"Morfolojik iskelet,{np.mean(morf_bilesen):.1f},{np.mean(morf_sure) * 1000:.1f}\n")
    f.write(f"Zhang-Suen,{np.mean(zs_bilesen):.1f},{np.mean(zs_sure) * 1000:.1f}\n")


# rapordaki görselleri ilk görüntüyle hazırladık
img, bozuk, ref = temizler[0], bozuklar[0], referanslar[0]
a = o.hat(bozuk)

adimlar = [
    (img, "Temiz"),
    (bozuk, "Bozulmuş"),
    (a["filtrelenmis"], "Median filtre"),
    (a["ikili"], "Blok Otsu"),
    (a["onarilmis"], "Opening + closing"),
    (o.zhang_suen_iskelet(a["onarilmis"]), "İskelet (Zhang-Suen)"),
    (o.morfolojik_iskelet(a["onarilmis"]), "Morfolojik iskelet"),
    (ref, "Referans"),
]
fig, eksenler = plt.subplots(2, 4, figsize=(12, 7))
for eksen, (resim, baslik) in zip(eksenler.ravel(), adimlar):
    eksen.imshow(resim, cmap="gray")
    eksen.set_title(baslik)
    eksen.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(SONUC_KLASORU, "adimlar.png"), dpi=150)
plt.close()

fig, eksenler = plt.subplots(1, 4, figsize=(13, 4))
for eksen, (ad, esikleme, esitle) in zip(eksenler, (("Tek eşik", "global", False),
                                                   ("Tek eşik + eşitleme", "global", True),
                                                   ("Blok Otsu", "blok", False),
                                                   ("Blok Otsu + eşitleme", "blok", True))):
    # soluk çizgiler bu görüntüde daha belli
    eksen.imshow(o.hat(bozuklar[1], "median", 3, esikleme, esitle)["onarilmis"], cmap="gray")
    eksen.set_title(ad)
    eksen.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(SONUC_KLASORU, "esikleme_karsilastirma.png"), dpi=150)
plt.close()

fig, eksenler = plt.subplots(1, 3, figsize=(10, 4))
for eksen, k in zip(eksenler, (3, 5, 7)):
    eksen.imshow(o.hat(bozuk, "median", k)["onarilmis"], cmap="gray")
    eksen.set_title(f"Closing {k} x {k}")
    eksen.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(SONUC_KLASORU, "closing_karsilastirma.png"), dpi=150)
plt.close()

fig, eksenler = plt.subplots(1, 3, figsize=(10, 4))
for eksen, (ad, filtre) in zip(eksenler, (("Median", "median"), ("Uyarlanabilir median", "uyarlanabilir"), ("Gauss", "gauss"))):
    eksen.imshow(o.hat(bozuk, filtre)["onarilmis"], cmap="gray")
    eksen.set_title(ad)
    eksen.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(SONUC_KLASORU, "filtre_karsilastirma.png"), dpi=150)
plt.close()

fig, eksenler = plt.subplots(1, 3, figsize=(10, 4))
for eksen, (resim, baslik) in zip(eksenler, ((a["onarilmis"], "Onarılmış"),
                                             (o.morfolojik_iskelet(a["onarilmis"]), "Morfolojik iskelet"),
                                             (o.zhang_suen_iskelet(a["onarilmis"]), "Zhang-Suen"))):
    eksen.imshow(resim, cmap="gray")
    eksen.set_title(baslik)
    eksen.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(SONUC_KLASORU, "iskelet_karsilastirma.png"), dpi=150)
plt.close()

print("\nTablolar ve görseller", SONUC_KLASORU, "klasörüne kaydedildi")
