
# ==========================
# 1. IMPORT THƯ VIỆN
# ==========================

import numpy as np
import cv2
import joblib

from skimage.feature import hog
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================
# 2. ĐỌC DỮ LIỆU
# ==========================

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Dữ liệu huấn luyện
train_data = datagen.flow_from_directory(
    "dataset",
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    subset="training",
    shuffle=False
)

# Dữ liệu validation
val_data = datagen.flow_from_directory(
    "dataset",
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# Lấy tên lớp theo đúng thứ tự nhãn
class_names = [
    name for name, index in
    sorted(train_data.class_indices.items(), key=lambda x: x[1])
]

print("Các lớp:", class_names)
print("Số ảnh train:", train_data.samples)
print("Số ảnh validation:", val_data.samples)


# ==========================
# 3. TRÍCH XUẤT ĐẶC TRƯNG HOG
# ==========================

def extract_hog(generator):

    features = []
    labels = []

    for i in range(len(generator)):

        # Lấy một batch ảnh và nhãn
        images, batch_labels = generator[i]

        for img in images:

            # Chuyển ảnh RGB sang ảnh xám
            gray = cv2.cvtColor(
                img,
                cv2.COLOR_RGB2GRAY
            )

            # Trích xuất đặc trưng HOG
            feature = hog(
                gray,
                orientations=9,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features.append(feature)

        # Chuyển nhãn dạng one-hot thành số lớp
        labels.extend(
            np.argmax(batch_labels, axis=1)
        )

    return np.array(features), np.array(labels)


print("\nĐang trích xuất HOG cho dữ liệu train...")
X_train, y_train = extract_hog(train_data)

print("Đang trích xuất HOG cho dữ liệu validation...")
X_val, y_val = extract_hog(val_data)

print("Kích thước Feature train:", X_train.shape)
print("Kích thước Feature validation:", X_val.shape)


# ==========================
# 4. HUẤN LUYỆN SVM
# ==========================

print("\n========== TRAIN SVM ==========")

svm_model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=1.0,
        probability=True,
        random_state=42
    )
)

# Huấn luyện SVM
svm_model.fit(X_train, y_train)

# Lưu mô hình
joblib.dump(svm_model, "svm_model.pkl")

# Dự đoán validation
svm_pred = svm_model.predict(X_val)

# Đánh giá
svm_acc = accuracy_score(y_val, svm_pred)

print("SVM Accuracy:", round(svm_acc * 100, 2), "%")

print("\nSVM Classification Report:")
print(classification_report(
    y_val,
    svm_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))


# ==========================
# 5. HUẤN LUYỆN RANDOM FOREST
# ==========================

print("\n========== TRAIN RANDOM FOREST ==========")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Huấn luyện Random Forest
rf_model.fit(X_train, y_train)

# Lưu mô hình
joblib.dump(rf_model, "random_forest_model.pkl")

# Dự đoán validation
rf_pred = rf_model.predict(X_val)

# Đánh giá
rf_acc = accuracy_score(y_val, rf_pred)

print("Random Forest Accuracy:",
      round(rf_acc * 100, 2), "%")

print("\nRandom Forest Classification Report:")
print(classification_report(
    y_val,
    rf_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))


# ==========================
# 6. TỔNG KẾT
# ==========================

print("\n========== KẾT QUẢ ==========")
print("SVM Accuracy:",
      round(svm_acc * 100, 2), "%")

print("Random Forest Accuracy:",
      round(rf_acc * 100, 2), "%")

print("\nĐã lưu hai mô hình:")
print("- svm_model.pkl")
print("- random_forest_model.pkl")