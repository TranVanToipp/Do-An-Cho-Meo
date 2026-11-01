# ==========================
# IMPORT THƯ VIỆN
# ==========================

# Xử lý mảng số
import numpy as np

# Vẽ biểu đồ
import matplotlib.pyplot as plt

# Vẽ Confusion Matrix đẹp hơn
import seaborn as sns

# Load model đã train
from tensorflow.keras.models import load_model

# Đọc dữ liệu ảnh theo thư mục
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Các hàm đánh giá mô hình
from sklearn.metrics import (
    confusion_matrix,       # Ma trận nhầm lẫn
    classification_report, # Precision, Recall, F1-score
    accuracy_score         # Accuracy
)

# ==========================
# BƯỚC 1: LOAD MODEL ĐÃ TRAIN
# ==========================
# Đọc file model đã lưu sau khi train
model = load_model("animal_model_best.keras", compile=False)

# ==========================
# BƯỚC 2: LOAD TẬP TEST
# ==========================

# Chuẩn hóa pixel ảnh:
# từ khoảng 0-255 -> 0-1
test_datagen = ImageDataGenerator(
    rescale=1./255
)

# Đọc toàn bộ ảnh trong thư mục test_dataset
# Mỗi thư mục sẽ tương ứng với 1 class
test_data = test_datagen.flow_from_directory(
    "test_dataset",

    # Resize tất cả ảnh về 128x128
    target_size=(128,128),

    # Mỗi lần đọc 32 ảnh
    batch_size=32,

    # Bài toán phân loại nhiều lớp
    class_mode='categorical',

    # Không xáo trộn dữ liệu
    # Giúp giữ đúng thứ tự ảnh
    # để so sánh nhãn thật và nhãn dự đoán
    shuffle=False
)

# Hiển thị tổng số ảnh test
print("Test images:", test_data.samples)

# ==========================
# BƯỚC 3: DỰ ĐOÁN TOÀN BỘ TẬP TEST
# ==========================

# Model dự đoán xác suất cho từng ảnh
predictions = model.predict(test_data)

# Ví dụ:
# [0.95,0.05]
# [0.20,0.80]
#
# Lấy vị trí xác suất lớn nhất
#
# 0 = cat
# 1 = dog
y_pred = np.argmax(
    predictions,
    axis=1
)

# Lấy nhãn thật của dataset
y_true = test_data.classes

# ==========================
# BƯỚC 4: TÍNH ACCURACY
# ==========================

# Accuracy =
# số ảnh đoán đúng / tổng số ảnh
acc = accuracy_score(
    y_true,
    y_pred
)

print("\nAccuracy:", round(acc*100,2), "%")

# ==========================
# BƯỚC 5: PRECISION
#         RECALL
#         F1-SCORE
# ==========================

# Sinh báo cáo đánh giá chi tiết
report = classification_report(
    y_true,
    y_pred,

    # Lấy tên class từ thư mục
    labels=list(range(len(test_data.class_indices))),
    target_names=[name for name, idx in sorted(test_data.class_indices.items(), key=lambda item: item[1])],
    zero_division=0
)

# In ra màn hình
print(report)

# Lưu báo cáo ra file txt
with open(
    "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# ==========================
# BƯỚC 6: TẠO CONFUSION MATRIX
# ==========================

# Tạo ma trận nhầm lẫn
#
# Ví dụ:
#
#          Predicted
#          Cat Dog
# Actual
# Cat      45   5
# Dog       3  47
#
# 45: mèo đoán đúng
# 47: chó đoán đúng
# 5 : mèo đoán nhầm chó
# 3 : chó đoán nhầm mèo
class_names = [name for name, idx in sorted(test_data.class_indices.items(), key=lambda item: item[1])]
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

# Tạo cửa sổ biểu đồ
plt.figure(figsize=(6,6))

# Vẽ Confusion Matrix dạng Heatmap
sns.heatmap(
    cm,

    # Hiển thị số lượng trong ô
    annot=True,

    # Hiển thị dạng số nguyên
    fmt='d',

    # Tô màu xanh
    cmap='Blues',

    # Tên nhãn trục X
    xticklabels=[name for name, idx in sorted(test_data.class_indices.items(), key=lambda item: item[1])],

    # Tên nhãn trục Y
    yticklabels=[name for name, idx in sorted(test_data.class_indices.items(), key=lambda item: item[1])]
)

# Tiêu đề biểu đồ
plt.title("Confusion Matrix")

# Trục X = kết quả dự đoán
plt.xlabel("Predicted")

# Trục Y = nhãn thực tế
plt.ylabel("Actual")

# Lưu hình ảnh ra file
plt.savefig(
    "confusion_matrix_v2.png"
)

# Hiển thị biểu đồ
plt.show()

# Thông báo hoàn thành
print("Đã lưu confusion_matrix_v2.png")