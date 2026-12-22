
# ==========================
# 1. IMPORT THƯ VIỆN
# ==========================

import numpy as np
import cv2
import joblib
import matplotlib.pyplot as plt

from skimage.feature import hog
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================
# 2. LOAD MÔ HÌNH
# ==========================

svm_model = joblib.load("svm_model.pkl")
rf_model = joblib.load("random_forest_model.pkl")

print("Đã tải SVM và Random Forest thành công!")


# ==========================
# 3. LOAD TẬP TEST
# ==========================

test_datagen = ImageDataGenerator(
    rescale=1./255
)

test_data = test_datagen.flow_from_directory(
    "test_dataset",
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

class_names = [
    name for name, index in
    sorted(test_data.class_indices.items(), key=lambda x: x[1])
]

print("Các lớp:", class_names)
print("Số ảnh test:", test_data.samples)


# ==========================
# 4. TRÍCH XUẤT HOG
# ==========================

def extract_hog(generator):

    features = []
    labels = []

    for i in range(len(generator)):

        images, batch_labels = generator[i]

        for img in images:

            gray = cv2.cvtColor(
                img,
                cv2.COLOR_RGB2GRAY
            )

            feature = hog(
                gray,
                orientations=9,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features.append(feature)

        labels.extend(
            np.argmax(batch_labels, axis=1)
        )

    return np.array(features), np.array(labels)


print("\nĐang trích xuất HOG cho tập test...")

X_test, y_true = extract_hog(test_data)



# ==========================
# 5. ĐÁNH GIÁ SVM
# ==========================

print("\n========== SVM ==========")

svm_pred = svm_model.predict(X_test)

svm_acc = accuracy_score(
    y_true,
    svm_pred
)

print("Accuracy:",
      round(svm_acc * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_true,
    svm_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

# Tính ma trận nhầm lẫn
cm_svm = confusion_matrix(
    y_true,
    svm_pred,
    labels=np.arange(len(class_names))
)

print("Confusion Matrix:")
print(cm_svm)

# Vẽ ma trận nhầm lẫn SVM
plt.figure(figsize=(7, 6))

plt.imshow(cm_svm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix - SVM (Test)")
plt.colorbar()

tick_marks = np.arange(len(class_names))

plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)

# Hiển thị số lượng dự đoán trong từng ô
for i in range(cm_svm.shape[0]):
    for j in range(cm_svm.shape[1]):
        plt.text(
            j, i,
            str(cm_svm[i, j]),
            ha="center",
            va="center",
            color="white" if cm_svm[i, j] > cm_svm.max() / 2 else "black",
            fontsize=12
        )

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

# Lưu hình ảnh
plt.savefig(
    "confusion_matrix_svm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Đã lưu hình: confusion_matrix_svm.png")



# ==========================
# 6. ĐÁNH GIÁ RANDOM FOREST
# ==========================

print("\n========== RANDOM FOREST ==========")

# Dự đoán bằng mô hình Random Forest
rf_pred = rf_model.predict(X_test)

# Tính Accuracy
rf_acc = accuracy_score(
    y_true,
    rf_pred
)

print("Accuracy:",
      round(rf_acc * 100, 2), "%")

# Classification Report
print("\nClassification Report:")

print(classification_report(
    y_true,
    rf_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

# Tính ma trận nhầm lẫn
cm_rf = confusion_matrix(
    y_true,
    rf_pred,
    labels=np.arange(len(class_names))
)

print("Confusion Matrix:")
print(cm_rf)

# Vẽ ma trận nhầm lẫn Random Forest
plt.figure(figsize=(7, 6))

plt.imshow(cm_rf, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix - Random Forest (Test)")
plt.colorbar()

tick_marks = np.arange(len(class_names))

plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)

# Hiển thị số lượng dự đoán trong từng ô
for i in range(cm_rf.shape[0]):
    for j in range(cm_rf.shape[1]):
        plt.text(
            j, i,
            str(cm_rf[i, j]),
            ha="center",
            va="center",
            color="white" if cm_rf[i, j] > cm_rf.max() / 2 else "black",
            fontsize=12
        )

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

# Lưu hình ảnh
plt.savefig(
    "confusion_matrix_rf.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Đã lưu hình: confusion_matrix_rf.png")


# ==========================
# 7. SO SÁNH KẾT QUẢ
# ==========================

print("\n========== SO SÁNH ==========")

print("SVM Accuracy:",
      round(svm_acc * 100, 2), "%")

print("Random Forest Accuracy:",
      round(rf_acc * 100, 2), "%")

print("\nĐã đánh giá xong hai mô hình!")