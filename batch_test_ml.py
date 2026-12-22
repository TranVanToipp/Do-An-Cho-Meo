
# ==========================
# 1. IMPORT THƯ VIỆN
# ==========================

import os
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
# 2. CẤU HÌNH
# ==========================

TEST_DIR = "test_dataset"

SVM_MODEL_PATH = "svm_model.pkl"
RF_MODEL_PATH = "random_forest_model.pkl"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

# Thư mục lưu kết quả
RESULT_DIR = "evaluation_results"

os.makedirs(RESULT_DIR, exist_ok=True)


# ==========================
# 3. LOAD MÔ HÌNH
# ==========================

print("\n========== LOAD MODELS ==========")

svm_model = joblib.load(SVM_MODEL_PATH)
rf_model = joblib.load(RF_MODEL_PATH)

print("Đã tải SVM thành công!")
print("Đã tải Random Forest thành công!")


# ==========================
# 4. LOAD TẬP TEST
# ==========================

print("\n========== LOAD TEST DATA ==========")

test_datagen = ImageDataGenerator(
    rescale=1./255
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

class_names = [
    name for name, index in
    sorted(
        test_data.class_indices.items(),
        key=lambda x: x[1]
    )
]

print("Các lớp:", class_names)
print("Tổng số ảnh test:", test_data.samples)

if test_data.samples == 0:
    raise ValueError("Không tìm thấy ảnh trong thư mục test_dataset!")


# ==========================
# 5. TRÍCH XUẤT HOG
# ==========================

def extract_hog(generator):

    features = []
    labels = []

    for i in range(len(generator)):

        images, batch_labels = generator[i]

        for img in images:

            # Chuyển RGB sang ảnh xám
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

        # Lấy nhãn thực tế
        labels.extend(
            np.argmax(batch_labels, axis=1)
        )

    return np.array(features), np.array(labels)


print("\n========== EXTRACT HOG ==========")

X_test, y_true = extract_hog(test_data)

print("Kích thước dữ liệu HOG:", X_test.shape)
print("Số lượng nhãn thực tế:", len(y_true))


# ==========================
# 6. HÀM LƯU CLASSIFICATION REPORT
# ==========================

def save_classification_report(
    model_name,
    accuracy,
    report,
    filename
):

    file_path = os.path.join(
        RESULT_DIR,
        filename
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(f"Model: {model_name}\n")
        f.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write(report)

    print("Đã lưu báo cáo:", file_path)


# ==========================
# 7. HÀM VẼ CONFUSION MATRIX
# ==========================

def save_confusion_matrix(
    cm,
    model_name,
    filename
):

    plt.figure(figsize=(7, 6))

    plt.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    plt.title(f"Confusion Matrix - {model_name} (Test)")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))

    plt.xticks(tick_marks, class_names)
    plt.yticks(tick_marks, class_names)

    # Hiển thị số lượng trong từng ô
    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                ),
                fontsize=12
            )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    file_path = os.path.join(
        RESULT_DIR,
        filename
    )

    plt.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Đã lưu Confusion Matrix:", file_path)


# ==========================
# 8. ĐÁNH GIÁ SVM
# ==========================

print("\n========== SVM ==========")

svm_pred = svm_model.predict(X_test)

# Accuracy
svm_acc = accuracy_score(
    y_true,
    svm_pred
)

print("Accuracy:", round(svm_acc * 100, 2), "%")

# Classification Report
svm_report = classification_report(
    y_true,
    svm_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(svm_report)

# Lưu báo cáo SVM
save_classification_report(
    "SVM",
    svm_acc,
    svm_report,
    "classification_report_svm_test.txt"
)

# Confusion Matrix
cm_svm = confusion_matrix(
    y_true,
    svm_pred,
    labels=np.arange(len(class_names))
)

print("Confusion Matrix SVM:")
print(cm_svm)

# Lưu hình Confusion Matrix
save_confusion_matrix(
    cm_svm,
    "SVM",
    "confusion_matrix_svm.png"
)


# ==========================
# 9. ĐÁNH GIÁ RANDOM FOREST
# ==========================

print("\n========== RANDOM FOREST ==========")

rf_pred = rf_model.predict(X_test)

# Accuracy
rf_acc = accuracy_score(
    y_true,
    rf_pred
)

print("Accuracy:", round(rf_acc * 100, 2), "%")

# Classification Report
rf_report = classification_report(
    y_true,
    rf_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(rf_report)

# Lưu báo cáo Random Forest
save_classification_report(
    "Random Forest",
    rf_acc,
    rf_report,
    "classification_report_rf_test.txt"
)

# Confusion Matrix
cm_rf = confusion_matrix(
    y_true,
    rf_pred,
    labels=np.arange(len(class_names))
)

print("Confusion Matrix Random Forest:")
print(cm_rf)

# Lưu hình Confusion Matrix
save_confusion_matrix(
    cm_rf,
    "Random Forest",
    "confusion_matrix_rf.png"
)


# ==========================
# 10. SO SÁNH KẾT QUẢ
# ==========================

print("\n========== SO SÁNH KẾT QUẢ ==========")

print(
    "SVM Accuracy:",
    round(svm_acc * 100, 2),
    "%"
)

print(
    "Random Forest Accuracy:",
    round(rf_acc * 100, 2),
    "%"
)

# Tạo file tổng hợp
comparison_path = os.path.join(
    RESULT_DIR,
    "comparison_report_ml.txt"
)

with open(
    comparison_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("SO SÁNH KẾT QUẢ SVM VÀ RANDOM FOREST\n")
    f.write("=" * 45 + "\n\n")

    f.write(f"Số ảnh test: {test_data.samples}\n\n")

    f.write(
        f"SVM Accuracy: {svm_acc * 100:.2f}%\n"
    )

    f.write(
        f"Random Forest Accuracy: {rf_acc * 100:.2f}%\n"
    )

    f.write("\n\n========== SVM REPORT ==========\n")
    f.write(svm_report)

    f.write("\n\n========== RANDOM FOREST REPORT ==========\n")
    f.write(rf_report)

print("\nĐã lưu file tổng hợp:", comparison_path)

print("\n========================================")
print("ĐÁNH GIÁ HOÀN TẤT!")
print("========================================")
