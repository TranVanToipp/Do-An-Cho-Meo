import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
from PIL import Image, ImageTk, ImageOps
from skimage.feature import hog
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image


# ============================================================
# 1. CAU HINH
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CNN_MODEL_PATH = os.path.join(BASE_DIR, "animal_model_best.keras")
SVM_MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
RF_MODEL_PATH = os.path.join(BASE_DIR, "random_forest_model.pkl")

# Phai giong train.py / train_ml.py
IMAGE_SIZE = (128, 128)       # (width, height)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"

# flow_from_directory sap xep thu muc theo alphabet: cat=0, dog=1
CLASS_NAMES = ["cat", "dog"]
MODEL_NAMES = ["CNN", "SVM", "Random Forest"]

# Accuracy tren tap test theo ket qua ban da chay.
# Cap nhat lai neu ban chay danh gia tren tap test lan nua.
MODEL_ACCURACY = {
    "CNN": 71.66,
    "SVM": 76.65,
    "Random Forest": 73.16,
}


# ============================================================
# 2. TAI MO HINH
# ============================================================

def load_all_models():
    paths = {
        "CNN": CNN_MODEL_PATH,
        "SVM": SVM_MODEL_PATH,
        "Random Forest": RF_MODEL_PATH,
    }

    for name, path in paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Khong tim thay file mo hinh {name}:\n{path}\n\n"
                "Hay dat animal_model_best.keras, svm_model.pkl va "
                "random_forest_model.pkl cung thu muc voi app.py."
            )

    cnn = load_model(CNN_MODEL_PATH, compile=False)
    svm = joblib.load(SVM_MODEL_PATH)
    rf = joblib.load(RF_MODEL_PATH)
    return cnn, svm, rf


def get_expected_feature_count(model):
    """Lay so feature dau vao cua sklearn model hoac Pipeline."""
    count = getattr(model, "n_features_in_", None)

    if count is None and hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            count = getattr(step, "n_features_in_", None)
            if count is not None:
                break

    if count is None and hasattr(model, "steps"):
        for _, step in reversed(model.steps):
            count = getattr(step, "n_features_in_", None)
            if count is not None:
                break

    return int(count) if count is not None else None


def expected_hog_length():
    """So chieu HOG voi anh 128x128, cell 16x16, block 2x2, 9 bins."""
    width, height = IMAGE_SIZE
    cell_w, cell_h = HOG_PIXELS_PER_CELL
    cells_x = width // cell_w
    cells_y = height // cell_h
    blocks_x = cells_x - HOG_CELLS_PER_BLOCK[0] + 1
    blocks_y = cells_y - HOG_CELLS_PER_BLOCK[1] + 1
    return (
        blocks_x * blocks_y
        * HOG_CELLS_PER_BLOCK[0] * HOG_CELLS_PER_BLOCK[1]
        * HOG_ORIENTATIONS
    )


# ============================================================
# 3. TIEN XU LY ANH
# ============================================================

def prepare_cnn_image(file_path):
    """Tien xu ly CNN: RGB, resize 128x128, chia 255."""
    img = keras_image.load_img(
        file_path,
        target_size=(IMAGE_SIZE[1], IMAGE_SIZE[0]),
        color_mode="rgb",
        interpolation="nearest",
    )
    array = keras_image.img_to_array(img).astype("float32")
    array = np.expand_dims(array, axis=0)
    return array / 255.0


def extract_hog(file_path, model):
    """
    Trich xuat HOG theo train_ml.py da cung cap:
    resize 128x128 -> RGB [0,1] -> grayscale -> HOG 16x16.
    """
    with Image.open(file_path) as source:
        img = ImageOps.exif_transpose(source).convert("RGB")
        # flow_from_directory mac dinh dung nearest interpolation
        img = img.resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        rgb = np.asarray(img, dtype=np.float32) / 255.0

    # He so grayscale giong cv2.COLOR_RGB2GRAY trong train_ml.py
    gray = (
        0.299 * rgb[:, :, 0]
        + 0.587 * rgb[:, :, 1]
        + 0.114 * rgb[:, :, 2]
    ).astype(np.float32)

    features = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm=HOG_BLOCK_NORM,
        feature_vector=True,
    )
    features = np.asarray(features, dtype=np.float32).reshape(1, -1)

    expected = get_expected_feature_count(model)
    actual = features.shape[1]
    configured = expected_hog_length()

    if actual != configured:
        raise ValueError(
            f"Cau hinh HOG trong app tao ra {actual} features, "
            f"trong khi cau hinh hien tai phai tao {configured}."
        )

    if expected is not None and actual != expected:
        raise ValueError(
            f"Khong khop so luong HOG features!\n"
            f"- App dang tao: {actual}\n"
            f"- Model da hoc: {expected}\n\n"
            "Train_ml.py va app.py phai dung cung IMAGE_SIZE, "
            "pixels_per_cell, cells_per_block va orientations. "
            "Code train ban cung cap dung pixels_per_cell=(16,16), "
            "nen hay train lai SVM va Random Forest bang code do, "
            "sau do chay lai app.py."
        )

    return features


# ============================================================
# 4. CHUAN HOA NHAN VA LAY XAC SUAT
# ============================================================

def normalize_label(value):
    value_text = str(value).strip().lower()

    if value_text in ("cat", "cats", "0", "0.0"):
        return "cat"
    if value_text in ("dog", "dogs", "1", "1.0"):
        return "dog"

    try:
        number = int(value)
        if number == 0:
            return "cat"
        if number == 1:
            return "dog"
    except (TypeError, ValueError, OverflowError):
        pass

    raise ValueError(
        f"Khong xac dinh duoc nhan '{value}'. "
        "Kiem tra thu tu lop khi huan luyen."
    )


def get_model_classes(model):
    classes = getattr(model, "classes_", None)

    if classes is None and hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            classes = getattr(step, "classes_", None)
            if classes is not None:
                break

    return list(classes) if classes is not None else [0, 1]


# ============================================================
# 5. DU DOAN BANG CNN
# ============================================================

def predict_cnn(model, file_path):
    batch = prepare_cnn_image(file_path)
    raw = np.asarray(model.predict(batch, verbose=0), dtype=float)

    if raw.ndim != 2 or raw.shape[0] != 1:
        raise ValueError(f"Dau ra CNN khong hop le: shape={raw.shape}")

    if raw.shape[1] == 2:
        probabilities = raw[0]

        # Neu dau ra la logits thi chuyen sang softmax.
        if (
            np.any(probabilities < 0)
            or not np.isclose(np.sum(probabilities), 1.0, atol=0.05)
        ):
            shifted = probabilities - np.max(probabilities)
            exp_values = np.exp(shifted)
            probabilities = exp_values / np.sum(exp_values)

    elif raw.shape[1] == 1:
        # Truong hop CNN dung sigmoid voi nhan 0=cat, 1=dog.
        dog_probability = float(raw[0, 0])
        if not 0.0 <= dog_probability <= 1.0:
            dog_probability = 1.0 / (1.0 + np.exp(-dog_probability))
        probabilities = np.array(
            [1.0 - dog_probability, dog_probability], dtype=float
        )
    else:
        raise ValueError(
            f"CNN co {raw.shape[1]} dau ra. "
            "Ung dung can 2 dau ra softmax hoac 1 dau ra sigmoid."
        )

    probabilities = np.clip(probabilities, 0.0, 1.0)
    total = float(np.sum(probabilities))
    if total <= 0:
        raise ValueError("CNN tra ve xac suat khong hop le.")
    probabilities /= total

    index = int(np.argmax(probabilities))
    return CLASS_NAMES[index], float(probabilities[index]), probabilities


# ============================================================
# 6. DU DOAN BANG SVM / RANDOM FOREST
# ============================================================

def predict_ml(model, file_path):
    features = extract_hog(file_path, model)
    predicted_value = model.predict(features)[0]
    predicted_label = normalize_label(predicted_value)

    probabilities = None
    confidence = None

    if hasattr(model, "predict_proba"):
        raw_probabilities = np.asarray(model.predict_proba(features)[0], dtype=float)
        model_classes = get_model_classes(model)

        mapped = {"cat": 0.0, "dog": 0.0}
        for index, class_value in enumerate(model_classes):
            if index < len(raw_probabilities):
                mapped[normalize_label(class_value)] = float(raw_probabilities[index])

        probabilities = np.array([mapped["cat"], mapped["dog"]], dtype=float)
        total = float(np.sum(probabilities))
        if total > 0:
            probabilities /= total
            confidence = float(
                probabilities[0] if predicted_label == "cat" else probabilities[1]
            )

    return predicted_label, confidence, probabilities


# ============================================================
# 7. TAI MO HINH
# ============================================================

try:
    cnn_model, svm_model, rf_model = load_all_models()
    print("Da tai thanh cong CNN, SVM va Random Forest.")
except Exception as error:
    temp = tk.Tk()
    temp.withdraw()
    messagebox.showerror("Loi tai mo hinh", str(error))
    temp.destroy()
    sys.exit(1)


# ============================================================
# 8. GIAO DIEN
# ============================================================

root = tk.Tk()
root.title("Animal Recognition - Nhan dien cho meo")
root.geometry("1180x760")
root.minsize(980, 650)
root.configure(bg="#f3f6fa")

style = ttk.Style()
try:
    style.theme_use("clam")
except tk.TclError:
    pass

style.configure(
    "Treeview",
    font=("Arial", 10),
    rowheight=34,
    background="white",
    fieldbackground="white",
)
style.configure(
    "Treeview.Heading",
    font=("Arial", 10, "bold"),
    background="#dbeafe",
    foreground="#17365d",
    padding=8,
)

title_label = tk.Label(
    root,
    text="HỆ THỐNG NHẬN DIỆN CHÓ VÀ MÈO",
    font=("Arial", 21, "bold"),
    bg="#f3f6fa",
    fg="#17365d",
)
title_label.pack(pady=(12, 2))

subtitle_label = tk.Label(
    root,
    text="So sánh kết quả từ CNN, SVM và Random Forest",
    font=("Arial", 10),
    bg="#f3f6fa",
    fg="#64748b",
)
subtitle_label.pack(pady=(0, 10))

main_frame = tk.Frame(root, bg="#f3f6fa")
main_frame.pack(fill="both", expand=True, padx=16, pady=5)
main_frame.grid_columnconfigure(0, weight=1, uniform="panels")
main_frame.grid_columnconfigure(1, weight=1, uniform="panels")
main_frame.grid_rowconfigure(0, weight=1)

# Khung trai: anh va nut chon anh
left_panel = tk.Frame(main_frame, bg="#f3f6fa")
left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
left_panel.grid_rowconfigure(0, weight=1)
left_panel.grid_columnconfigure(0, weight=1)

image_frame = tk.LabelFrame(
    left_panel,
    text="Ảnh đầu vào",
    font=("Arial", 11, "bold"),
    bg="white",
    fg="#17365d",
    padx=8,
    pady=8,
)
image_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
image_frame.grid_rowconfigure(0, weight=1)
image_frame.grid_columnconfigure(0, weight=1)

img_label = tk.Label(
    image_frame,
    text="Chọn ảnh chó hoặc mèo để bắt đầu",
    font=("Arial", 11),
    bg="white",
    fg="#64748b",
)
img_label.grid(row=0, column=0, sticky="nsew")

select_button = tk.Button(
    left_panel,
    text="Chọn ảnh và nhận diện",
    font=("Arial", 12, "bold"),
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=12,
    pady=11,
)
select_button.grid(row=1, column=0, sticky="ew", pady=(0, 8))

status_label = tk.Label(
    left_panel,
    text="Sẵn sàng nhận diện",
    font=("Arial", 9),
    bg="#f3f6fa",
    fg="#64748b",
    wraplength=450,
)
status_label.grid(row=2, column=0, sticky="ew")

# Khung phai: bang ket qua va accuracy
right_panel = tk.Frame(main_frame, bg="#f3f6fa")
right_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
right_panel.grid_columnconfigure(0, weight=1)

result_frame = tk.LabelFrame(
    right_panel,
    text="Kết quả dự đoán của 3 mô hình",
    font=("Arial", 11, "bold"),
    bg="#f3f6fa",
    fg="#17365d",
    padx=8,
    pady=8,
)
result_frame.grid(row=0, column=0, sticky="ew")

result_table = ttk.Treeview(
    result_frame,
    columns=("model", "prediction", "confidence"),
    show="headings",
    height=3,
)
result_table.heading("model", text="Mô hình")
result_table.heading("prediction", text="Dự đoán")
result_table.heading("confidence", text="Độ tin cậy")
result_table.column("model", anchor="center", width=150)
result_table.column("prediction", anchor="center", width=130)
result_table.column("confidence", anchor="center", width=130)
result_table.pack(fill="x", expand=True)

for model_name in MODEL_NAMES:
    result_table.insert(
        "", "end", iid=model_name, values=(model_name, "Chưa có", "--")
    )

summary_frame = tk.LabelFrame(
    right_panel,
    text="Kết quả tổng hợp",
    font=("Arial", 11, "bold"),
    bg="white",
    fg="#17365d",
    padx=8,
    pady=8,
)
summary_frame.grid(row=1, column=0, sticky="ew", pady=(10, 8))

final_prediction_label = tk.Label(
    summary_frame,
    text="Chưa có kết quả",
    font=("Arial", 17, "bold"),
    bg="white",
    fg="#17365d",
)
final_prediction_label.pack(pady=(2, 3))

consensus_label = tk.Label(
    summary_frame,
    text="Kết quả đồng thuận: --",
    font=("Arial", 10),
    bg="white",
    fg="#475569",
    wraplength=480,
)
consensus_label.pack()

accuracy_frame = tk.LabelFrame(
    right_panel,
    text="Accuracy trên tập kiểm tra",
    font=("Arial", 11, "bold"),
    bg="#f3f6fa",
    fg="#17365d",
    padx=8,
    pady=8,
)
accuracy_frame.grid(row=2, column=0, sticky="ew")

accuracy_table = ttk.Treeview(
    accuracy_frame,
    columns=("model", "accuracy"),
    show="headings",
    height=3,
)
accuracy_table.heading("model", text="Mô hình")
accuracy_table.heading("accuracy", text="Accuracy")
accuracy_table.column("model", anchor="center", width=220)
accuracy_table.column("accuracy", anchor="center", width=220)
accuracy_table.pack(fill="x", expand=True)

for model_name in MODEL_NAMES:
    accuracy_table.insert(
        "", "end",
        values=(model_name, f"{MODEL_ACCURACY[model_name]:.2f}%"),
    )

average_accuracy = sum(MODEL_ACCURACY.values()) / len(MODEL_ACCURACY)
average_label = tk.Label(
    accuracy_frame,
    text=f"Accuracy trung bình: {average_accuracy:.2f}%",
    font=("Arial", 10, "bold"),
    bg="#f3f6fa",
    fg="#17365d",
)
average_label.pack(pady=(6, 0))

result_note = tk.Label(
    right_panel,
    text=(
        "Độ tin cậy là xác suất dự đoán trên ảnh đang chọn; "
        "Accuracy là kết quả đánh giá trên tập kiểm tra."
    ),
    font=("Arial", 9),
    bg="#f3f6fa",
    fg="#64748b",
    wraplength=500,
    justify="left",
)
result_note.grid(row=3, column=0, sticky="ew", pady=(8, 0))


# ============================================================
# 9. CHON ANH VA NHAN DIEN
# ============================================================

def reset_prediction_display():
    for model_name in MODEL_NAMES:
        result_table.item(
            model_name, values=(model_name, "Đang xử lý...", "--")
        )
    final_prediction_label.config(
        text="Đang tổng hợp kết quả...", fg="#17365d"
    )
    consensus_label.config(text="Vui lòng chờ trong giây lát...")


def upload_image():
    file_path = filedialog.askopenfilename(
        title="Chọn ảnh chó hoặc mèo",
        filetypes=[
            ("Tệp hình ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("Tất cả tệp", "*.*"),
        ],
    )
    if not file_path:
        return

    select_button.config(state="disabled")
    root.config(cursor="watch")
    status_label.config(
        text="Đang nhận diện bằng CNN, SVM và Random Forest...",
        fg="#b7791f",
    )
    reset_prediction_display()
    root.update_idletasks()

    try:
        # Hien thi anh va giu nguyen ti le
        with Image.open(file_path) as source:
            preview = ImageOps.exif_transpose(source).convert("RGB")
            preview.thumbnail((500, 430), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview)

        img_label.config(image=photo, text="")
        img_label.image = photo

        # Thuc hien du doan rieng tung mo hinh
        results = {}
        results["CNN"] = predict_cnn(cnn_model, file_path)
        results["SVM"] = predict_ml(svm_model, file_path)
        results["Random Forest"] = predict_ml(rf_model, file_path)

        # Cap nhat bang ket qua
        for model_name in MODEL_NAMES:
            prediction, confidence, _ = results[model_name]
            confidence_text = (
                f"{confidence * 100:.2f}%"
                if confidence is not None
                else "Không hỗ trợ"
            )
            result_table.item(
                model_name,
                values=(model_name, prediction.upper(), confidence_text),
            )

        # Tong hop bang bo phieu da so, khong lay trung binh confidence
        votes = {"cat": 0, "dog": 0}
        for prediction, _, _ in results.values():
            votes[prediction] += 1

        if votes["cat"] > votes["dog"]:
            final_label = "cat"
        else:
            final_label = "dog"

        vote_count = votes[final_label]
        final_color = "#2563eb" if final_label == "cat" else "#15803d"

        final_prediction_label.config(
            text=f"Kết quả cuối cùng: {final_label.upper()}",
            fg=final_color,
        )
        consensus_label.config(
            text=(
                f"{vote_count}/3 mô hình đồng thuận "
                f"({vote_count / 3 * 100:.2f}%)  |  "
                f"CAT: {votes['cat']} phiếu, DOG: {votes['dog']} phiếu"
            )
        )
        status_label.config(
            text="Đã nhận diện xong bằng cả 3 mô hình.",
            fg="#15803d",
        )

    except Exception as error:
        status_label.config(
            text="Đã xảy ra lỗi khi nhận diện.",
            fg="#dc2626",
        )
        messagebox.showerror(
            "Lỗi nhận diện",
            "Không thể nhận diện ảnh:\n\n"
            f"{error}\n\n"
            "Lưu ý: train_ml.py và app.py phải dùng cùng cấu hình HOG. "
            "Code train bạn gửi dùng pixels_per_cell=(16,16). "
            "Nếu model .pkl cũ được train bằng cấu hình khác, hãy train "
            "lại SVM và Random Forest rồi chạy lại app.py.",
        )

    finally:
        root.config(cursor="")
        select_button.config(state="normal")


select_button.config(command=upload_image)

root.mainloop()
