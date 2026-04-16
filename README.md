# Yapay-Sinir-Ag-
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-3.x-11557C?style=for-the-badge&logo=matplotlib&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-1.x-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

# 🧠 LAB04 — Algılayıcılar ve Basit Yapay Sinir Ağları

> **Denetimli Öğrenme Laboratuvarı** — Wine veri seti üzerinde Perceptron/ANN modeli ile kapsamlı hiperparametre analizi.

Bu proje, `scikit-learn` kütüphanesinin `MLPClassifier` modeli kullanılarak yapay sinir ağlarının temel dinamiklerini deneysel olarak incelemeyi amaçlamaktadır. Veri ön işleme, aktivasyon fonksiyonları ve öğrenme oranının model performansına etkileri sistematik olarak analiz edilmiştir.

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Deneysel Kurulum](#-deneysel-kurulum)
- [Dosya Yapısı](#-dosya-yapısı)
- [Kurulum ve Çalıştırma](#-kurulum-ve-çalıştırma)
- [Deneyler ve Sonuçlar](#-deneyler-ve-sonuçlar)
  - [Ham Veri ile Eğitim](#1-ham-veri-ile-eğitim)
  - [Standardizasyonun Etkisi](#2-standardizasyonun-etkisi)
  - [Aktivasyon Fonksiyonları](#3-aktivasyon-fonksiyonları-sigmoid-vs-relu)
  - [Learning Rate Analizi](#4-learning-rate-analizi)
- [Özet Tablo](#-özet-tablo)
- [Temel Çıkarımlar](#-temel-çıkarımlar)
- [Lisans](#-lisans)

---

## 🎯 Proje Hakkında

Bu laboratuvar çalışması aşağıdaki araştırma sorularını yanıtlamaktadır:

| # | Araştırma Sorusu |
|---|-----------------|
| 1 | Veri standardizasyonu yapay sinir ağı performansını nasıl etkiler? |
| 2 | Sigmoid ve ReLU aktivasyon fonksiyonlarının öğrenme dinamikleri nasıl farklılaşır? |
| 3 | Öğrenme oranı (LR) çok yüksek, uygun veya çok düşük olduğunda ne olur? |
| 4 | Perceptron/ANN'nin temel çalışma mekanizması nedir? |

---

## 🔬 Deneysel Kurulum

| Parametre | Değer |
|-----------|-------|
| **Veri Seti** | `sklearn.datasets.load_wine()` |
| **Örnek Sayısı** | 178 (13 özellik, 3 sınıf) |
| **Eğitim / Test** | %80 / %20 (stratified) |
| **Model** | `MLPClassifier` (50 nöron, tek gizli katman) |
| **Optimizer** | SGD (Stochastic Gradient Descent) |
| **Epoch** | 300 |

---

## 📁 Dosya Yapısı

```
Lab04_UmmuhanNilay_Guney/
│
├── lab04_ham_veri.py                    # Ham veri ile model eğitimi
├── lab04_islenmis_veri.py               # Standardize veri + hiperparametre analizi
├── README.md                            # Bu dosya
│
├── ham_veri_loss_accuracy.png           # Ham veri loss & accuracy eğrileri
├── ham_veri_confusion_matrix.png        # Ham veri confusion matrix
├── karsilastirma_ham_vs_std.png         # Ham vs Standardize karşılaştırma
├── karsilastirma_confusion_matrix.png   # Ham vs Standardize confusion matrix
├── aktivasyon_karsilastirma.png         # Sigmoid vs ReLU eğrileri
├── aktivasyon_confusion_matrix.png      # Sigmoid vs ReLU confusion matrix
├── learning_rate_karsilastirma.png      # LR karşılaştırma eğrileri
└── learning_rate_confusion_matrix.png   # LR confusion matrix
```

---

## 🚀 Kurulum ve Çalıştırma

### Gereksinimler

```bash
pip install numpy scikit-learn matplotlib
```

### Çalıştırma

```bash
# 1. Ham veri ile model eğitimi
python lab04_ham_veri.py

# 2. Standardize veri + hiperparametre analizi
python lab04_islenmis_veri.py
```

> **Not:** Her iki script de çalıştırıldığında grafikleri otomatik olarak `.png` dosyaları olarak kaydeder ve ekranda gösterir.

---

## 📊 Deneyler ve Sonuçlar

### 1. Ham Veri ile Eğitim

Ölçeklendirme yapılmadan eğitilen model, özelliklerin farklı ölçekleri nedeniyle anlamlı örüntüler çıkaramamıştır.

| Metrik | Sonuç |
|--------|-------|
| Accuracy | **%38.89** |
| F1-Score | 0.2178 |
| Son Loss | 4.1026 |

<p align="center">
  <img src="ham_veri_loss_accuracy.png" alt="Ham Veri Loss ve Accuracy" width="700" />
</p>

- ❌ Model yalnızca çoğunluk sınıfını (class_1) tahmin etmektedir
- ❌ Loss eğrisinde ciddi dalgalanma ve yakınsama yok
- ❌ Tüm class_0 ve class_2 örnekleri yanlış sınıflandırılmış

---

### 2. Standardizasyonun Etkisi

`StandardScaler` uygulandığında performans dramatik şekilde artmıştır:

| Metrik | Ham Veri | Standardize | Değişim |
|--------|----------|-------------|---------|
| Accuracy | %38.89 | **%94.44** | 📈 +55.55 pp |
| F1-Score | 0.2178 | **0.9443** | 📈 +0.7265 |
| Son Loss | 4.1026 | **0.0104** | 📉 -99.7% |

<p align="center">
  <img src="karsilastirma_ham_vs_std.png" alt="Ham vs Standardize Karşılaştırma" width="700" />
</p>

<p align="center">
  <img src="karsilastirma_confusion_matrix.png" alt="Confusion Matrix Karşılaştırma" width="700" />
</p>

> **Bulgu:** Standardizasyon, gradyan tabanlı optimizasyon için kritik öneme sahiptir. Tüm özellikleri aynı ölçeğe getirerek dengeli ve hızlı yakınsamayı mümkün kılar.

---

### 3. Aktivasyon Fonksiyonları (Sigmoid vs ReLU)

Standardize veri üzerinde iki aktivasyon fonksiyonu karşılaştırılmıştır:

| Metrik | Sigmoid | ReLU |
|--------|---------|------|
| Accuracy | **%100.00** | %94.44 |
| F1-Score | **1.0000** | 0.9443 |
| Son Loss | 0.0746 | **0.0104** |
| Süre | 0.472 sn | **0.370 sn** |

<p align="center">
  <img src="aktivasyon_karsilastirma.png" alt="Aktivasyon Fonksiyonları Karşılaştırma" width="700" />
</p>

<p align="center">
  <img src="aktivasyon_confusion_matrix.png" alt="Aktivasyon Confusion Matrix" width="700" />
</p>

> **Bulgu:** Sığ ağlarda Sigmoid iyi performans gösterebilir; derin ağlarda ise vanishing gradient nedeniyle ReLU tercih edilir.

---

### 4. Learning Rate Analizi

Üç farklı öğrenme oranı denenmiştir:

| LR | Accuracy | F1-Score | Son Loss | Durum |
|----|----------|----------|----------|-------|
| **1.0** | %97.22 | 0.9720 | 0.0001 | ⚠️ Overshooting riski |
| **0.001** | %94.44 | 0.9444 | 0.1457 | ✅ Kararlı öğrenme |
| **1e-7** | %13.89 | 0.1419 | 1.3773 | ❌ Öğrenemedi |

<p align="center">
  <img src="learning_rate_karsilastirma.png" alt="Learning Rate Karşılaştırma" width="700" />
</p>

<p align="center">
  <img src="learning_rate_confusion_matrix.png" alt="Learning Rate Confusion Matrix" width="700" />
</p>

| LR Değeri | Açıklama |
|-----------|----------|
| **1.0** | Büyük adımlarla hızlı iner ama optimum noktayı aşabilir (overshooting) |
| **0.001** | Küçük ama kararlı adımlarla güvenilir şekilde yakınsar |
| **1e-7** | Adımlar o kadar küçüktür ki 300 epoch'ta anlamlı öğrenme gerçekleşmez |

---

## 📋 Özet Tablo

| # | Deney | Accuracy | F1-Score | Son Loss |
|---|-------|----------|----------|----------|
| 1 | Ham Veri | %38.89 | 0.2178 | 4.1026 |
| 2 | Standardize Veri | %94.44 | 0.9443 | 0.0104 |
| 3 | Sigmoid (logistic) | **%100.00** | **1.0000** | 0.0746 |
| 4 | ReLU | %94.44 | 0.9443 | 0.0104 |
| 5 | LR = 1.0 | %97.22 | 0.9720 | 0.0001 |
| 6 | LR = 0.001 | %94.44 | 0.9444 | 0.1457 |
| 7 | LR = 1e-7 | %13.89 | 0.1419 | 1.3773 |

---

## 💡 Temel Çıkarımlar

1. **Standardizasyon zorunludur** — Yapay sinir ağlarında veri ön işleme atlamak, modelin tamamen başarısız olmasına neden olabilir.

2. **Learning Rate dengesi kritiktir** — Ne çok büyük (overshooting) ne de çok küçük (öğrenememe) olmalıdır; "Goldilocks" prensibi geçerlidir.

3. **Aktivasyon fonksiyonu seçimi mimariye bağlıdır** — Sığ ağlarda Sigmoid yeterli olabilir; derin ağlarda vanishing gradient nedeniyle ReLU standart tercihtir.

4. **ANN modeli**, ileri yayılım → kayıp hesabı → geri yayılım → ağırlık güncelleme döngüsüyle iteratif olarak öğrenir.

---

## 🛠️ Teknolojiler

| Kütüphane | Kullanım |
|-----------|----------|
| `scikit-learn` | MLPClassifier, StandardScaler, metrikler |
| `matplotlib` | Grafik çizimi ve görselleştirme |
| `numpy` | Sayısal hesaplamalar |

---

## 📄 Lisans

Bu proje eğitim amaçlı hazırlanmıştır.

---

<p align="center">
  <b>Ummuhan Nilay Güney</b> · YZM0206 Denetimli Öğrenme Laboratuvarı
</p>
