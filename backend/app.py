from pathlib import Path
from io import BytesIO

import cv2
import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify
from flask_cors import CORS
from skimage.feature import hog
from tensorflow.keras.models import load_model


# =========================================================
# 1. KHỞI TẠO FLASK
# =========================================================

app = Flask(__name__)

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
            ]
        }
    },
)


# =========================================================
# 2. ĐƯỜNG DẪN MODEL VÀ DATASET
# =========================================================
# Cấu trúc dự kiến:
#
# Nhan dien con vat/
# ├── animal_model_best.keras
# ├── svm_model.pkl
# ├── random_forest_model.pkl
# ├── dataset/
# │   ├── cat/
# │   └── dog/
# └── backend/
#     ├── app.py
#     └── .venv/
#
# Nếu model/dataset của bạn nằm ở vị trí khác, hãy chỉnh BASE_DIR.

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

CNN_PATH = BASE_DIR / "animal_model_best.keras"
SVM_PATH = BASE_DIR / "svm_model.pkl"
RF_PATH = BASE_DIR / "random_forest_model.pkl"

IMAGE_SIZE = (128, 128)


# =========================================================
# 3. KIỂM TRA VÀ TẢI MODEL
# =========================================================

if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {DATASET_DIR}")

CLASS_NAMES = sorted(
    folder.name
    for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

if len(CLASS_NAMES) != 2:
    raise RuntimeError(
        f"Backend cần đúng 2 lớp cat/dog. "
        f"Hiện tìm thấy: {CLASS_NAMES}"
    )

for model_path in [CNN_PATH, SVM_PATH, RF_PATH]:
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

print("Đang tải CNN:", CNN_PATH)
cnn_model = load_model(CNN_PATH, compile=False)
print("Đã tải CNN.")

print("Đang tải SVM:", SVM_PATH)
svm_model = joblib.load(SVM_PATH)

print("Đang tải Random Forest:", RF_PATH)
rf_model = joblib.load(RF_PATH)

print("Đã tải SVM và Random Forest.")
print("Thứ tự nhãn:", CLASS_NAMES)


MODEL_NAMES = {
    "CNN": "CNN",
    "SVM": "SVM",
    "RF": "Random Forest",
    "ENSEMBLE": "Kết hợp CNN + SVM + RF",
}


# =========================================================
# 4. TIỀN XỬ LÝ ẢNH
# =========================================================

def preprocess_cnn(image):
    """
    Tiền xử lý ảnh cho CNN.

    Lưu ý: cách resize và chuẩn hóa phải giống lúc huấn luyện CNN.
    """
    resized = image.resize(
        IMAGE_SIZE,
        Image.Resampling.NEAREST
    )

    image_array = np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0

    return np.expand_dims(image_array, axis=0)


def preprocess_hog(image):
    """
    Tiền xử lý ảnh cho SVM và Random Forest.

    HOG:
    - Resize 128x128
    - Chuyển RGB sang grayscale
    - orientations = 9
    - pixels_per_cell = (16, 16)
    - cells_per_block = (2, 2)
    - block_norm = L2-Hys

    Các tham số phải khớp với train_ml.py.
    """
    resized = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    rgb = np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    feature = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )

    return feature.reshape(1, -1)


# =========================================================
# 5. ÁNH XẠ NHÃN MODEL VỀ CLASS_NAMES
# =========================================================

def class_index_from_label(label):
    """
    Chuyển nhãn 0/1 hoặc cat/dog về vị trí trong CLASS_NAMES.
    """

    if isinstance(label, (int, np.integer)):
        index = int(label)

        if 0 <= index < len(CLASS_NAMES):
            return index

    label_text = str(label).lower()

    for index, class_name in enumerate(CLASS_NAMES):
        if label_text == class_name.lower():
            return index

    raise ValueError(
        f"Không ánh xạ được nhãn model: {label}"
    )


# =========================================================
# 6. DỰ ĐOÁN BẰNG CNN
# =========================================================

def predict_cnn(cnn_input):
    raw_prediction = np.asarray(
        cnn_model.predict(
            cnn_input,
            verbose=0
        )
    ).reshape(-1)

    # CNN có 1 output sigmoid.
    if len(raw_prediction) == 1:
        positive_probability = float(raw_prediction[0])

        probabilities = np.array(
            [
                1.0 - positive_probability,
                positive_probability,
            ],
            dtype=np.float64,
        )

    # CNN có 2 output softmax.
    else:
        probabilities = raw_prediction.astype(
            np.float64
        )

    # Đảm bảo xác suất hợp lệ.
    probabilities = np.clip(
        probabilities,
        0.0,
        1.0
    )

    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            "Số output CNN không khớp số lớp dataset. "
            f"CNN output={len(probabilities)}, "
            f"classes={len(CLASS_NAMES)}"
        )

    total = probabilities.sum()

    if total <= 0:
        raise ValueError(
            "CNN trả về xác suất không hợp lệ."
        )

    probabilities = probabilities / total

    predicted_index = int(
        np.argmax(probabilities)
    )

    return {
        "prediction": CLASS_NAMES[predicted_index],
        "confidence": float(
            probabilities[predicted_index] * 100
        ),
        "probabilities": {
            class_name: float(
                probabilities[index] * 100
            )
            for index, class_name in enumerate(CLASS_NAMES)
        },
    }


# =========================================================
# 7. DỰ ĐOÁN BẰNG SVM / RANDOM FOREST
# =========================================================

def predict_sklearn(model, hog_feature):
    predicted_label = model.predict(
        hog_feature
    )[0]

    predicted_index = class_index_from_label(
        predicted_label
    )

    probabilities = np.zeros(
        len(CLASS_NAMES),
        dtype=np.float64
    )

    if hasattr(model, "predict_proba"):
        raw_probabilities = model.predict_proba(
            hog_feature
        )[0]

        # Với sklearn Pipeline, classes_ thường nằm ở estimator cuối.
        estimator = model

        if hasattr(model, "steps"):
            estimator = model.steps[-1][1]

        model_classes = getattr(
            estimator,
            "classes_",
            None
        )

        if model_classes is not None:
            for index, class_label in enumerate(model_classes):
                class_index = class_index_from_label(
                    class_label
                )

                probabilities[class_index] = float(
                    raw_probabilities[index]
                )

        probability_sum = probabilities.sum()

        if probability_sum > 0:
            probabilities /= probability_sum
        else:
            probabilities[predicted_index] = 1.0

    else:
        probabilities[predicted_index] = 1.0

    return {
        "prediction": CLASS_NAMES[predicted_index],
        "confidence": float(
            probabilities[predicted_index] * 100
        ),
        "probabilities": {
            class_name: float(
                probabilities[index] * 100
            )
            for index, class_name in enumerate(CLASS_NAMES)
        },
    }


# =========================================================
# 8. BỎ PHIẾU ĐA SỐ (MAJORITY VOTING)
# =========================================================

def majority_vote(model_results):
    """
    Mỗi mô hình CNN, SVM, RF đóng góp một phiếu.

    Ví dụ:
        CNN = cat
        SVM = dog
        RF  = cat

    Kết quả:
        cat = 2 phiếu
        dog = 1 phiếu

    Nếu hòa phiếu, ưu tiên kết quả CNN.
    """

    counts = {
        class_name: 0
        for class_name in CLASS_NAMES
    }

    for result in model_results.values():
        predicted_class = result["prediction"]
        counts[predicted_class] += 1

    max_votes = max(counts.values())

    tied_classes = [
        class_name
        for class_name, count in counts.items()
        if count == max_votes
    ]

    if len(tied_classes) == 1:
        final_prediction = tied_classes[0]
        tie_break = None
    else:
        final_prediction = model_results["CNN"]["prediction"]
        tie_break = "CNN"

    total_models = len(model_results)

    vote_percentages = {
        class_name: round(
            counts[class_name] / total_models * 100,
            2
        )
        for class_name in CLASS_NAMES
    }

    # QUAN TRỌNG:
    # Tạo bản sao kết quả model, tránh đưa trực tiếp object
    # đang được tham chiếu ở nơi khác vào JSON.
    safe_model_results = {}

    for model_name, result in model_results.items():
        safe_model_results[model_name] = {
            "prediction": str(result["prediction"]),
            "confidence": float(result["confidence"]),
            "probabilities": {
                str(class_name): float(probability)
                for class_name, probability
                in result["probabilities"].items()
            },
        }

    return {
        "prediction": str(final_prediction),
        # Đây là tỷ lệ phiếu đồng thuận, không phải xác suất AI đúng.
        "confidence": float(
            vote_percentages[final_prediction]
        ),
        "probabilities": vote_percentages,
        "votes": counts,
        "tie_break": tie_break,
        "model_results": safe_model_results,
    }


# =========================================================
# 9. API KIỂM TRA BACKEND
# =========================================================

@app.get("/api/health")
def health():
    return jsonify({
        "success": True,
        "message": "Flask Backend đang hoạt động",
        "models": [
            "CNN",
            "SVM",
            "RF",
            "ENSEMBLE",
        ],
        "classes": CLASS_NAMES,
    })


# =========================================================
# 10. API NHẬN DIỆN ẢNH
# =========================================================

@app.post("/api/predict")
def predict():
    # Kiểm tra ảnh được gửi lên.
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "Chưa gửi ảnh lên.",
        }), 400

    selected_model = request.form.get(
        "model",
        "CNN"
    ).upper()

    if selected_model not in MODEL_NAMES:
        return jsonify({
            "success": False,
            "message": (
                "Model không hợp lệ. "
                "Chọn CNN, SVM, RF hoặc ENSEMBLE."
            ),
        }), 400

    try:
        # Đọc và kiểm tra dữ liệu ảnh
        image_bytes = request.files["image"].read()

        if not image_bytes:
            return jsonify({
                "success": False,
                "message": "File ảnh rỗng.",
            }), 400

        with Image.open(
            BytesIO(image_bytes)
        ) as opened_image:
            image = opened_image.convert("RGB")

        results = {}

        # ---------------- CNN ----------------
        if selected_model in ("CNN", "ENSEMBLE"):
            cnn_input = preprocess_cnn(image)

            results["CNN"] = predict_cnn(
                cnn_input
            )

        # HOG chỉ cần tính một lần nếu chọn SVM/RF/ENSEMBLE.
        hog_feature = None

        if selected_model in ("SVM", "RF", "ENSEMBLE"):
            hog_feature = preprocess_hog(image)

        # ---------------- SVM ----------------
        if selected_model in ("SVM", "ENSEMBLE"):
            results["SVM"] = predict_sklearn(
                svm_model,
                hog_feature
            )

        # ---------------- Random Forest ----------------
        if selected_model in ("RF", "ENSEMBLE"):
            results["RF"] = predict_sklearn(
                rf_model,
                hog_feature
            )

        # ---------------- Kết hợp 3 model ----------------
        if selected_model == "ENSEMBLE":
            final_result = majority_vote(
                results
            )

            response_model = MODEL_NAMES[
                "ENSEMBLE"
            ]

        else:
            # Tạo bản sao độc lập để tránh circular reference.
            selected_result = results[
                selected_model
            ]

            final_result = {
                "prediction": selected_result["prediction"],
                "confidence": selected_result["confidence"],
                "probabilities": dict(
                    selected_result["probabilities"]
                ),
                "model_results": {
                    selected_model: {
                        "prediction": selected_result["prediction"],
                        "confidence": selected_result["confidence"],
                        "probabilities": dict(
                            selected_result["probabilities"]
                        ),
                    }
                },
            }

            response_model = MODEL_NAMES[
                selected_model
            ]

        # ---------------- Kết quả trả về frontend ----------------
        final_result.update({
            "success": True,
            "message": "Nhận diện thành công",
            "model": response_model,
            "selected_model": selected_model,
            "class_names": CLASS_NAMES,
        })

        return jsonify(final_result)

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
    ) as exc:
        app.logger.exception(
            "Lỗi xử lý ảnh hoặc dữ liệu đầu vào"
        )

        return jsonify({
            "success": False,
            "message": str(exc),
        }), 400

    except Exception:
        app.logger.exception(
            "Lỗi khi dự đoán"
        )

        return jsonify({
            "success": False,
            "message": (
                "Có lỗi xảy ra khi nhận diện. "
                "Hãy kiểm tra model và thư viện đã cài."
            ),
        }), 500


# =========================================================
# 11. CHẠY FLASK
# =========================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False,
    )
