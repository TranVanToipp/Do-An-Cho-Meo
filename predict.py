import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = "animal_model_best.keras"
IMAGE_PATH = "test/test.jpeg"

# flow_from_directory sap xep class theo thu tu alphabet; code train in class_indices de xac nhan.
CLASSES = ["cat", "dog"]

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Khong tim thay {MODEL_PATH}. Hay chay train.py truoc va dam bao file model nam cung thu muc."
    )
if not os.path.isfile(IMAGE_PATH):
    raise FileNotFoundError(
        f"Khong tim thay anh: {IMAGE_PATH}. Hay sua IMAGE_PATH cho dung duong dan anh can thu."
    )

model = load_model(MODEL_PATH, compile=False)

img = image.load_img(
    IMAGE_PATH,
    target_size=(128, 128),
    color_mode="rgb",
    interpolation="nearest"
)
img_array = image.img_to_array(img).astype("float32")
img_array = np.expand_dims(img_array, axis=0) / 255.0

prediction = model.predict(img_array, verbose=0)[0]
class_index = int(np.argmax(prediction))
confidence = float(prediction[class_index]) * 100

print("Con vat la:", CLASSES[class_index])
print("Do tin cay cua du doan:", round(confidence, 2), "%")
