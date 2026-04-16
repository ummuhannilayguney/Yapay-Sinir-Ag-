# =============================================================================
# LAB04 - Algılayıcılar ve Basit Yapay Sinir Ağları
# Dosya 2: Standardize Veri ve Hiperparametre Analizi
# Öğrenci: Ummuhan Nilay Güney
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)
import time
import warnings
warnings.filterwarnings("ignore")

# --- Türkçe karakter desteği için matplotlib ayarı ---
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 120

# =============================================================================
# 1. VERİ SETİNİN YÜKLENMESİ VE HAZIRLANMASI
# =============================================================================
print("=" * 70)
print("  LAB04 - STANDARDİZE VERİ VE HİPERPARAMETRE ANALİZİ")
print("=" * 70)

wine = load_wine()
X = wine.data
y = wine.target
classes = np.unique(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nVeri seti boyutu      : {X.shape}")
print(f"Eğitim seti boyutu   : {X_train.shape}")
print(f"Test seti boyutu     : {X_test.shape}")

# =============================================================================
# 2. STANDARDİZASYON
# =============================================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nStandardizasyon uygulandı.")
print(f"  Eğitim seti ortalama (ilk 3 özellik): {X_train_scaled.mean(axis=0)[:3].round(4)}")
print(f"  Eğitim seti std     (ilk 3 özellik): {X_train_scaled.std(axis=0)[:3].round(4)}")

# =============================================================================
# Yardımcı Fonksiyon: Model eğitimi ve değerlendirme
# =============================================================================
def train_and_evaluate(X_tr, X_te, y_tr, y_te, activation='relu',
                       lr=0.01, n_epochs=300, label="Model"):
    """
    Verilen parametrelerle MLPClassifier oluşturur, epoch bazında eğitir.
    Loss eğrisi, accuracy, f1, confusion matrix döner.
    """
    model = MLPClassifier(
        hidden_layer_sizes=(50,),
        activation=activation,
        solver='sgd',
        learning_rate_init=lr,
        max_iter=1,
        random_state=42,
        warm_start=False
    )

    loss_list = []
    acc_list = []

    start_time = time.time()
    for epoch in range(n_epochs):
        model.partial_fit(X_tr, y_tr, classes=classes)
        loss_list.append(model.loss_)
        y_pred_e = model.predict(X_te)
        acc_list.append(accuracy_score(y_te, y_pred_e))
    elapsed = time.time() - start_time

    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average='weighted')
    cm = confusion_matrix(y_te, y_pred)

    return {
        'label': label,
        'loss_curve': loss_list,
        'acc_curve': acc_list,
        'accuracy': acc,
        'f1_score': f1,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'elapsed': elapsed,
        'model': model
    }


# =============================================================================
# 3. HAM VERİ vs STANDARDİZE VERİ KARŞILAŞTIRMASI
# =============================================================================
print("\n" + "=" * 70)
print("  BÖLÜM 1: HAM VERİ vs STANDARDİZE VERİ KARŞILAŞTIRMASI")
print("=" * 70)

result_ham = train_and_evaluate(X_train, X_test, y_train, y_test,
                                 activation='relu', lr=0.01,
                                 label="Ham Veri (ReLU, lr=0.01)")

result_std = train_and_evaluate(X_train_scaled, X_test_scaled, y_train, y_test,
                                 activation='relu', lr=0.01,
                                 label="Standardize Veri (ReLU, lr=0.01)")

for r in [result_ham, result_std]:
    print(f"\n  [{r['label']}]")
    print(f"    Accuracy     : {r['accuracy']:.4f}")
    print(f"    F1-Score     : {r['f1_score']:.4f}")
    print(f"    Son Loss     : {r['loss_curve'][-1]:.4f}")
    print(f"    Eğitim Süresi: {r['elapsed']:.3f} sn")

# --- Karşılaştırma Grafikleri ---
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Loss karşılaştırması
n_ep = len(result_ham['loss_curve'])
axes[0].plot(range(1, n_ep + 1), result_ham['loss_curve'],
             color='#e74c3c', linewidth=1.5, alpha=0.8, label='Ham Veri')
axes[0].plot(range(1, n_ep + 1), result_std['loss_curve'],
             color='#3498db', linewidth=1.5, alpha=0.8, label='Standardize Veri')
axes[0].set_title('Ham vs Standardize - Loss Karşılaştırması',
                   fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch', fontsize=11)
axes[0].set_ylabel('Loss', fontsize=11)
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Accuracy karşılaştırması
axes[1].plot(range(1, n_ep + 1), result_ham['acc_curve'],
             color='#e74c3c', linewidth=1.5, alpha=0.8, label='Ham Veri')
axes[1].plot(range(1, n_ep + 1), result_std['acc_curve'],
             color='#3498db', linewidth=1.5, alpha=0.8, label='Standardize Veri')
axes[1].set_title('Ham vs Standardize - Accuracy Karşılaştırması',
                   fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch', fontsize=11)
axes[1].set_ylabel('Accuracy', fontsize=11)
axes[1].set_ylim(0, 1.05)
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('karsilastirma_ham_vs_std.png', bbox_inches='tight', dpi=150)
plt.show()

# Confusion Matrix yan yana
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
for ax, r, cmap_name in zip(axes2,
                              [result_ham, result_std],
                              ['Reds', 'Blues']):
    disp = ConfusionMatrixDisplay(confusion_matrix=r['confusion_matrix'],
                                   display_labels=wine.target_names)
    disp.plot(ax=ax, cmap=cmap_name, values_format='d')
    ax.set_title(f"{r['label']}\nAcc={r['accuracy']:.2%}",
                 fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('karsilastirma_confusion_matrix.png', bbox_inches='tight', dpi=150)
plt.show()


# =============================================================================
# 4. AKTİVASYON FONKSİYONLARI KARŞILAŞTIRMASI (Sigmoid vs ReLU)
# =============================================================================
print("\n" + "=" * 70)
print("  BÖLÜM 2: AKTİVASYON FONKSİYONLARI (Sigmoid vs ReLU)")
print("=" * 70)

result_sigmoid = train_and_evaluate(X_train_scaled, X_test_scaled,
                                     y_train, y_test,
                                     activation='logistic', lr=0.01,
                                     label="Sigmoid (logistic)")

result_relu = train_and_evaluate(X_train_scaled, X_test_scaled,
                                  y_train, y_test,
                                  activation='relu', lr=0.01,
                                  label="ReLU")

for r in [result_sigmoid, result_relu]:
    print(f"\n  [{r['label']}]")
    print(f"    Accuracy     : {r['accuracy']:.4f}")
    print(f"    F1-Score     : {r['f1_score']:.4f}")
    print(f"    Son Loss     : {r['loss_curve'][-1]:.4f}")
    print(f"    Eğitim Süresi: {r['elapsed']:.3f} sn")
    print(f"    Confusion Matrix:\n    {r['confusion_matrix']}")

# --- Aktivasyon Fonksiyonu Grafikleri ---
fig3, axes3 = plt.subplots(1, 2, figsize=(15, 5))

n_ep = len(result_sigmoid['loss_curve'])
axes3[0].plot(range(1, n_ep + 1), result_sigmoid['loss_curve'],
              color='#9b59b6', linewidth=1.5, alpha=0.8, label='Sigmoid')
axes3[0].plot(range(1, n_ep + 1), result_relu['loss_curve'],
              color='#e67e22', linewidth=1.5, alpha=0.8, label='ReLU')
axes3[0].set_title('Aktivasyon Fonksiyonları - Loss Karşılaştırması',
                    fontsize=13, fontweight='bold')
axes3[0].set_xlabel('Epoch', fontsize=11)
axes3[0].set_ylabel('Loss', fontsize=11)
axes3[0].legend(fontsize=10)
axes3[0].grid(True, alpha=0.3)

axes3[1].plot(range(1, n_ep + 1), result_sigmoid['acc_curve'],
              color='#9b59b6', linewidth=1.5, alpha=0.8, label='Sigmoid')
axes3[1].plot(range(1, n_ep + 1), result_relu['acc_curve'],
              color='#e67e22', linewidth=1.5, alpha=0.8, label='ReLU')
axes3[1].set_title('Aktivasyon Fonksiyonları - Accuracy Karşılaştırması',
                    fontsize=13, fontweight='bold')
axes3[1].set_xlabel('Epoch', fontsize=11)
axes3[1].set_ylabel('Accuracy', fontsize=11)
axes3[1].set_ylim(0, 1.05)
axes3[1].legend(fontsize=10)
axes3[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('aktivasyon_karsilastirma.png', bbox_inches='tight', dpi=150)
plt.show()

# Confusion Matrix yan yana
fig4, axes4 = plt.subplots(1, 2, figsize=(14, 5))
for ax, r, cmap_name in zip(axes4,
                              [result_sigmoid, result_relu],
                              ['Purples', 'Oranges']):
    disp = ConfusionMatrixDisplay(confusion_matrix=r['confusion_matrix'],
                                   display_labels=wine.target_names)
    disp.plot(ax=ax, cmap=cmap_name, values_format='d')
    ax.set_title(f"{r['label']}\nAcc={r['accuracy']:.2%}, F1={r['f1_score']:.2%}",
                 fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('aktivasyon_confusion_matrix.png', bbox_inches='tight', dpi=150)
plt.show()


# =============================================================================
# 5. LEARNING RATE (ÖĞRENME ORANI) ANALİZİ
# =============================================================================
print("\n" + "=" * 70)
print("  BÖLÜM 3: LEARNING RATE ANALİZİ (1.0, 0.001, 1e-7)")
print("=" * 70)

lr_values = [1.0, 0.001, 1e-7]
lr_labels = ['LR = 1.0 (Çok Yüksek)', 'LR = 0.001 (Optimal Aday)',
             'LR = 1e-7 (Çok Düşük)']
lr_colors = ['#e74c3c', '#2ecc71', '#3498db']
lr_results = []

for lr_val, lr_lab in zip(lr_values, lr_labels):
    r = train_and_evaluate(X_train_scaled, X_test_scaled,
                           y_train, y_test,
                           activation='relu', lr=lr_val,
                           n_epochs=300,
                           label=lr_lab)
    lr_results.append(r)
    print(f"\n  [{lr_lab}]")
    print(f"    Accuracy     : {r['accuracy']:.4f}")
    print(f"    F1-Score     : {r['f1_score']:.4f}")
    print(f"    Son Loss     : {r['loss_curve'][-1]:.6f}")
    print(f"    Min Loss     : {min(r['loss_curve']):.6f}")
    print(f"    Eğitim Süresi: {r['elapsed']:.3f} sn")
    print(f"    Confusion Matrix:\n    {r['confusion_matrix']}")

# --- Learning Rate Grafikleri ---
fig5, axes5 = plt.subplots(1, 2, figsize=(15, 5))

for r, col in zip(lr_results, lr_colors):
    n_ep = len(r['loss_curve'])
    axes5[0].plot(range(1, n_ep + 1), r['loss_curve'],
                  color=col, linewidth=1.5, alpha=0.8, label=r['label'])
    axes5[1].plot(range(1, n_ep + 1), r['acc_curve'],
                  color=col, linewidth=1.5, alpha=0.8, label=r['label'])

axes5[0].set_title('Learning Rate - Loss Karşılaştırması',
                    fontsize=13, fontweight='bold')
axes5[0].set_xlabel('Epoch', fontsize=11)
axes5[0].set_ylabel('Loss', fontsize=11)
axes5[0].legend(fontsize=9)
axes5[0].grid(True, alpha=0.3)
axes5[0].set_yscale('log')  # Log ölçeği ile daha iyi görünüm

axes5[1].set_title('Learning Rate - Accuracy Karşılaştırması',
                    fontsize=13, fontweight='bold')
axes5[1].set_xlabel('Epoch', fontsize=11)
axes5[1].set_ylabel('Accuracy', fontsize=11)
axes5[1].set_ylim(0, 1.05)
axes5[1].legend(fontsize=9)
axes5[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('learning_rate_karsilastirma.png', bbox_inches='tight', dpi=150)
plt.show()

# Confusion Matrix - LR karşılaştırması
fig6, axes6 = plt.subplots(1, 3, figsize=(18, 5))
cmaps = ['Reds', 'Greens', 'Blues']
for ax, r, cmap_name in zip(axes6, lr_results, cmaps):
    disp = ConfusionMatrixDisplay(confusion_matrix=r['confusion_matrix'],
                                   display_labels=wine.target_names)
    disp.plot(ax=ax, cmap=cmap_name, values_format='d')
    ax.set_title(f"{r['label']}\nAcc={r['accuracy']:.2%}",
                 fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('learning_rate_confusion_matrix.png', bbox_inches='tight', dpi=150)
plt.show()


# =============================================================================
# 6. TÜM SONUÇLARIN ÖZET TABLOSU
# =============================================================================
print("\n" + "=" * 70)
print("  GENEL ÖZET TABLOSU")
print("=" * 70)

all_results = [result_ham, result_std, result_sigmoid, result_relu] + lr_results

print(f"\n  {'Deney':<35} {'Accuracy':>10} {'F1-Score':>10} {'Son Loss':>12}")
print(f"  {'-'*35} {'-'*10} {'-'*10} {'-'*12}")
for r in all_results:
    print(f"  {r['label']:<35} {r['accuracy']:>10.4f} {r['f1_score']:>10.4f} "
          f"{r['loss_curve'][-1]:>12.6f}")

print(f"\n" + "=" * 70)
print("  Tüm grafik dosyaları kaydedildi:")
print("    -> karsilastirma_ham_vs_std.png")
print("    -> karsilastirma_confusion_matrix.png")
print("    -> aktivasyon_karsilastirma.png")
print("    -> aktivasyon_confusion_matrix.png")
print("    -> learning_rate_karsilastirma.png")
print("    -> learning_rate_confusion_matrix.png")
print("=" * 70)
