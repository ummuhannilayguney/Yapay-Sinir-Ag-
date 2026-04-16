# =============================================================================
# LAB04 - Algılayıcılar ve Basit Yapay Sinir Ağları
# Dosya 1: Ham Veri ile Model Eğitimi (Ölçeklendirme Yok)
# Öğrenci: Ummuhan Nilay Güney
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)
import warnings
warnings.filterwarnings("ignore")

# --- Türkçe karakter desteği için matplotlib ayarı ---
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 120

# =============================================================================
# 1. VERİ SETİNİN YÜKLENMESİ VE HAZIRLANMASI
# =============================================================================
print("=" * 65)
print("  LAB04 - HAM VERİ İLE PERCEPTRON / ANN MODELİ")
print("=" * 65)

# Wine veri setini yükle
wine = load_wine()
X = wine.data        # Özellikler (13 özellik)
y = wine.target      # Sınıf etiketleri (0, 1, 2)

print(f"\nVeri seti boyutu      : {X.shape}")
print(f"Özellik sayısı        : {X.shape[1]}")
print(f"Sınıf sayısı          : {len(np.unique(y))}")
print(f"Sınıf dağılımı        : {dict(zip(*np.unique(y, return_counts=True)))}")

# %80 eğitim - %20 test bölünmesi
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nEğitim seti boyutu    : {X_train.shape}")
print(f"Test seti boyutu      : {X_test.shape}")

# =============================================================================
# 2. MODEL OLUŞTURMA VE EĞİTME (HAM VERİ - ÖLÇEKLENDİRME YOK)
# =============================================================================

# MLPClassifier: Basit bir yapay sinir ağı modeli
# hidden_layer_sizes=(50,) : Tek gizli katman, 50 nöron
# max_iter=500             : Maksimum 500 epoch
# random_state=42          : Tekrarlanabilirlik
model_ham = MLPClassifier(
    hidden_layer_sizes=(50,),
    activation='relu',
    solver='sgd',
    learning_rate_init=0.01,
    max_iter=500,
    random_state=42,
    verbose=False
)

# Modeli eğitim verisi ile eğit
# Epoch bazında loss kaydı için partial_fit kullanacağız
classes = np.unique(y)
loss_curve_ham = []
accuracy_curve_ham = []

# İlk başlatma
model_ham_partial = MLPClassifier(
    hidden_layer_sizes=(50,),
    activation='relu',
    solver='sgd',
    learning_rate_init=0.01,
    max_iter=1,
    random_state=42,
    warm_start=False
)

print("\n" + "-" * 50)
print("Model eğitimi başlıyor (Ham Veri)...")
print("-" * 50)

# Epoch döngüsü ile eğitim
n_epochs = 300
for epoch in range(n_epochs):
    model_ham_partial.partial_fit(X_train, y_train, classes=classes)
    loss_curve_ham.append(model_ham_partial.loss_)
    y_pred_epoch = model_ham_partial.predict(X_test)
    accuracy_curve_ham.append(accuracy_score(y_test, y_pred_epoch))

print(f"Eğitim tamamlandı! ({n_epochs} epoch)")

# =============================================================================
# 3. PERFORMANS DEĞERLENDİRMESİ
# =============================================================================
y_pred_ham = model_ham_partial.predict(X_test)

accuracy_ham = accuracy_score(y_test, y_pred_ham)
f1_ham = f1_score(y_test, y_pred_ham, average='weighted')
cm_ham = confusion_matrix(y_test, y_pred_ham)

print("\n" + "=" * 50)
print("  HAM VERİ - PERFORMANS METRİKLERİ")
print("=" * 50)
print(f"\n  Accuracy  : {accuracy_ham:.4f}  ({accuracy_ham*100:.2f}%)")
print(f"  F1-Score  : {f1_ham:.4f}")
print(f"\n  Confusion Matrix:")
print(f"  {cm_ham}")
print(f"\n  Detaylı Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred_ham,
                            target_names=wine.target_names))

# =============================================================================
# 4. GRAFİK ÇİZİMLERİ
# =============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- Loss Eğrisi ---
axes[0].plot(range(1, n_epochs + 1), loss_curve_ham,
             color='#e74c3c', linewidth=1.5, alpha=0.85)
axes[0].set_title('Ham Veri - Loss (Kayıp) Değişimi', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=11)
axes[0].set_ylabel('Loss', fontsize=11)
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim(1, n_epochs)

# --- Accuracy Eğrisi ---
axes[1].plot(range(1, n_epochs + 1), accuracy_curve_ham,
             color='#2ecc71', linewidth=1.5, alpha=0.85)
axes[1].set_title('Ham Veri - Accuracy Değişimi', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=11)
axes[1].set_ylabel('Accuracy', fontsize=11)
axes[1].set_ylim(0, 1.05)
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(1, n_epochs)

plt.tight_layout()
plt.savefig('ham_veri_loss_accuracy.png', bbox_inches='tight', dpi=150)
plt.show()

# --- Confusion Matrix Görselleştirmesi ---
fig2, ax2 = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_ham,
                               display_labels=wine.target_names)
disp.plot(ax=ax2, cmap='Reds', values_format='d')
ax2.set_title('Ham Veri - Confusion Matrix', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('ham_veri_confusion_matrix.png', bbox_inches='tight', dpi=150)
plt.show()

# =============================================================================
# 5. ÖZET ÇIKTI
# =============================================================================
print("\n" + "=" * 65)
print("  ÖZET: HAM VERİ İLE MODEL SONUÇLARI")
print("=" * 65)
print(f"  Model Tipi         : MLPClassifier (50 nöron, ReLU, SGD)")
print(f"  Ölçeklendirme      : YOK (Ham Veri)")
print(f"  Epoch Sayısı       : {n_epochs}")
print(f"  Son Loss Değeri    : {loss_curve_ham[-1]:.4f}")
print(f"  Son Accuracy       : {accuracy_ham:.4f}")
print(f"  F1-Score           : {f1_ham:.4f}")
print(f"\n  Grafik dosyaları kaydedildi:")
print(f"    -> ham_veri_loss_accuracy.png")
print(f"    -> ham_veri_confusion_matrix.png")
print("=" * 65)
