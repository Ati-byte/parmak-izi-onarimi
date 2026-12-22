import cv2
import numpy as np
from skimage.morphology import skeletonize


def goruntu_oku(yol):
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(yol)
    return img


def gurultu_ekle(img, tuz_biber_orani=0.05, leke_sayisi=15, tohum=42):
    rng = np.random.default_rng(tohum)
    bozuk = img.copy()
    h, w = bozuk.shape

    # açık renkli lekeler çizgileri koparıyor
    for _ in range(leke_sayisi):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        r = int(rng.integers(2, 5))
        renk = int(rng.integers(200, 240))
        cv2.circle(bozuk, (x, y), r, renk, -1)

    rastgele = rng.random((h, w))
    bozuk[rastgele < tuz_biber_orani / 2] = 0
    bozuk[rastgele > 1 - tuz_biber_orani / 2] = 255
    return bozuk


def uyarlanabilir_median(img, smax=7):
    # pencere 3x3 başlıyor, ortanca değer de gürültü çıkarsa pencereyi büyütüyoruz
    # (Gonzalez'deki uyarlanabilir median algoritması)
    pad = smax // 2
    genis = np.pad(img, pad, mode="edge").astype(np.int32)
    sonuc = img.copy()
    h, w = img.shape

    for i in range(h):
        for j in range(w):
            boyut = 3
            while True:
                k = boyut // 2
                pencere = genis[i + pad - k:i + pad + k + 1, j + pad - k:j + pad + k + 1]
                zmin = pencere.min()
                zmax = pencere.max()
                zmed = int(np.median(pencere))
                zxy = genis[i + pad, j + pad]

                if zmin < zmed < zmax:
                    # piksel gürültü değilse olduğu gibi kalıyor
                    sonuc[i, j] = zxy if zmin < zxy < zmax else zmed
                    break
                boyut += 2
                if boyut > smax:
                    sonuc[i, j] = zmed
                    break
    return sonuc


def filtrele(img, yontem="median"):
    if yontem == "median":
        return cv2.medianBlur(img, 3)
    if yontem == "uyarlanabilir":
        return uyarlanabilir_median(img)
    if yontem == "gauss":
        return cv2.GaussianBlur(img, (3, 3), 0)
    raise ValueError(yontem)


def global_otsu(img):
    # köşelerdeki beyaz boşluklar histogramı bozmasın diye
    # eşiği sadece parmak bölgesindeki piksellerden buluyoruz
    parmak = img[img < 250].reshape(-1, 1)
    esik, _ = cv2.threshold(parmak, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # çizgiler koyu, morfoloji beyaz üzerinde çalıştığı için ters çeviriyoruz
    return np.where(img <= esik, 255, 0).astype(np.uint8)


def blok_otsu(img, blok=48, min_std=12, max_oran=0.7):
    # parmak her yere aynı kuvvetle basılmadığı için tek eşik yetmiyor,
    # görüntüyü bloklara bölüp her bloğa ayrı Otsu uyguluyoruz
    h, w = img.shape
    ikili = np.zeros_like(img)
    for i in range(0, h, blok):
        for j in range(0, w, blok):
            parca = img[i:i + blok, j:j + blok]
            parmak = parca[parca < 250]
            # çizgi yoksa (düz arka plan) bloğu boş bırakıyoruz
            if parmak.size < 50 or parmak.std() < min_std:
                continue
            esik, _ = cv2.threshold(parmak.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            sonuc = np.where(parca <= esik, 255, 0)
            # neredeyse hepsi çizgi çıktıysa orada çizgi değil koyu bir leke var
            if (sonuc > 0).mean() > max_oran:
                continue
            ikili[i:i + blok, j:j + blok] = sonuc
    return ikili


def ikili_yap(img, yontem="blok"):
    if yontem == "blok":
        return blok_otsu(img)
    return global_otsu(img)


def kucuk_parcalari_sil(ikili, min_alan=20):
    n, etiket, bilgi, _ = cv2.connectedComponentsWithStats(ikili, connectivity=8)
    temiz = np.zeros_like(ikili)
    for i in range(1, n):
        if bilgi[i, cv2.CC_STAT_AREA] >= min_alan:
            temiz[etiket == i] = 255
    return temiz


def morfolojik_onarim(ikili, closing_boyut=3, min_alan=20):
    kare = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    acilmis = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, kare)
    acilmis = kucuk_parcalari_sil(acilmis, min_alan)

    kare2 = cv2.getStructuringElement(cv2.MORPH_RECT, (closing_boyut, closing_boyut))
    return cv2.morphologyEx(acilmis, cv2.MORPH_CLOSE, kare2)


def morfolojik_iskelet(ikili):
    # şekli her turda biraz aşındırıyoruz, opening'in sildiği yerler iskelete ekleniyor
    kare = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    a = ikili.copy()
    iskelet = np.zeros_like(ikili)
    while cv2.countNonZero(a) > 0:
        acilmis = cv2.morphologyEx(a, cv2.MORPH_OPEN, kare)
        iskelet = cv2.bitwise_or(iskelet, cv2.subtract(a, acilmis))
        a = cv2.erode(a, kare)
    return iskelet


def zhang_suen_iskelet(ikili):
    return skeletonize(ikili > 0).astype(np.uint8) * 255


def hat(img, filtre="median", closing_boyut=3, esikleme="blok", esitle=False):
    adimlar = {}
    adimlar["filtrelenmis"] = filtrele(img, filtre)
    if esitle:
        adimlar["filtrelenmis"] = cv2.equalizeHist(adimlar["filtrelenmis"])
    adimlar["ikili"] = ikili_yap(adimlar["filtrelenmis"], esikleme)
    adimlar["onarilmis"] = morfolojik_onarim(adimlar["ikili"], closing_boyut)
    return adimlar


def referans_ikili(temiz, esikleme="blok", esitle=False):
    # temiz görüntüde de ter gözenekleri ve küçük lekeler var,
    # onları da aynı opening/closing ile temizleyip referans yapıyoruz
    if esitle:
        temiz = cv2.equalizeHist(temiz)
    return morfolojik_onarim(ikili_yap(temiz, esikleme))


def bilesen_sayisi(ikili):
    n, _ = cv2.connectedComponents(ikili, connectivity=8)
    return n - 1


def olc(sonuc, referans):
    # referanstan farklı çıkan piksellerin yüzdesi
    hata = np.mean(sonuc != referans) * 100
    return hata, bilesen_sayisi(sonuc)
