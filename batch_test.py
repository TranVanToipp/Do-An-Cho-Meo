
# ==========================
# 1. IMPORT THƯ VIỆN
# ==========================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# ==========================
# 2. LOAD MODEL ĐÃ HUẤN LUYỆN
# ==========================

MODEL_PATH = "animal_model_best.keras"
TEST_DIR = "test_dataset"

print("Đang tải mô hình CNN...")

model = load_model(
    MODEL_PATH,
    compile=False
)

print("Đã tải mô hình CNN thành công!")


# ==========================
# 3. LOAD TẬP TEST
# ==========================

test_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(128, 128),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

# Lấy tên lớp theo đúng thứ tự mã hóa
class_names = [
    name for name, index in
    sorted(
        test_data.class_indices.items(),
        key=lambda item: item[1]
    )
]

print("\nCác lớp:", class_names)
print("Số ảnh Test:", test_data.samples)

if len(class_names) != 2:
    raise ValueError(
        f"Mô hình yêu cầu 2 lớp, nhưng phát hiện: {class_names}"
    )


# ==========================
# 4. DỰ ĐOÁN TẬP TEST
# ==========================

print("\nĐang dự đoán tập Test...")

test_data.reset()

predictions = model.predict(
    test_data,
    verbose=1
)

# Chuyển xác suất thành nhãn dự đoán
y_pred = np.argmax(
    predictions,
    axis=1
)

# Nhãn thực tế
y_true = test_data.classes


# ==========================
# 5. TÍNH ACCURACY
# ==========================

acc = accuracy_score(
    y_true,
    y_pred
)

print("\n========== CNN - TEST ==========")

print(
    "Accuracy:",
    round(acc * 100, 2),
    "%"
)


# ==========================
# 6. PRECISION, RECALL, F1-SCORE
# ==========================

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Lưu báo cáo riêng cho CNN trên tập Test
with open(
    "classification_report_cnn_test.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(
        f"Accuracy: {acc * 100:.2f}%\n\n"
    )
    file.write(report)


# ==========================
# 7. TẠO CONFUSION MATRIX
# ==========================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(class_names))
)

print("\nConfusion Matrix:")
print(cm)


# ==========================
# 8. VẼ CONFUSION MATRIX
# ==========================

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    annot_kws={"size": 14}
)

plt.title(
    "Confusion Matrix - CNN (Test)",
    fontsize=14
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

# Lưu hình độ phân giải cao
plt.savefig(
    "confusion_matrix_cnn_test.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nĐã lưu hình: confusion_matrix_cnn_test.png")


# ==========================
# 9. KẾT THÚC ĐÁNH GIÁ
# ==========================

print("\n========== KẾT QUẢ CNN ==========")

print(
    "Accuracy:",
    round(acc * 100, 2),
    "%"
)

print("Tổng số ảnh kiểm thử:", test_data.samples)

print("\nĐã đánh giá xong mô hình CNN trên tập Test!")
