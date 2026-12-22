# Parmak İzi Onarımı ve İskelet Çıkarımı

Sayısal Görüntü İşleme dersi projesi. Gürültülü parmak izi görüntülerini median filtre, blok Otsu eşikleme ve morfolojik işlemlerle onarıp iskeletini çıkarıyoruz.

## Kurulum

```
pip install -r requirements.txt
```

FVC2004 veri setinin DB2_B kısmını http://bias.csr.unibo.it/fvc2004/download.asp adresinden indirip `data/FVC2004/DB2_B` klasörüne açın. Klasörde `101_1.tif` gibi 80 görüntü olmalı.

## Çalıştırma

```
python deney.py
```

Tablolar (csv) ve görseller `sonuclar` klasörüne kaydediliyor.

- `onarim.py`: bütün işlem adımları
- `deney.py`: karşılaştırmaları yapıp tabloları ve görselleri üretiyor
