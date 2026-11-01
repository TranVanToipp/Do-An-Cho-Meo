
# ==========================
# 1. IMPORT THƯ VIỆN
# ==========================

import numpy as np
import cv2
import joblib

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

print("Confusion Matrix:")

print(confusion_matrix(
    y_true,
    svm_pred,
    labels=np.arange(len(class_names))
))


# ==========================
# 6. ĐÁNH GIÁ RANDOM FOREST
# ==========================

print("\n========== RANDOM FOREST ==========")

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(
    y_true,
    rf_pred
)

print("Accuracy:",
      round(rf_acc * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_true,
    rf_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

print("Confusion Matrix:")

print(confusion_matrix(
    y_true,
    rf_pred,
    labels=np.arange(len(class_names))
))


# ==========================
# 7. SO SÁNH KẾT QUẢ
# ==========================

print("\n========== SO SÁNH ==========")

print("SVM Accuracy:",
      round(svm_acc * 100, 2), "%")

print("Random Forest Accuracy:",
      round(rf_acc * 100, 2), "%")

print("\nĐã đánh giá xong hai mô hình!")