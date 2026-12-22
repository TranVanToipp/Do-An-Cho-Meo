
import os
import hashlib
from collections import defaultdict
from PIL import Image

# Hai thư mục dữ liệu cần kiểm tra
DATASETS = {
    "Train": "dataset",
    "Test": "test_dataset"
}

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def calculate_hash(file_path):
    """Tính mã SHA256 để phát hiện ảnh trùng lặp."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def check_image(file_path):
    """Kiểm tra ảnh có thể mở và đọc được hay không."""
    try:
        with Image.open(file_path) as img:
            img.verify()

        # Mở lại và đọc dữ liệu ảnh thực tế
        with Image.open(file_path) as img:
            img.load()

        return True

    except Exception:
        return False


def scan_dataset():
    valid_images = defaultdict(int)
    invalid_images = []
    duplicate_images = defaultdict(list)
    hash_map = {}

    total_images = 0

    for dataset_name, dataset_path in DATASETS.items():

        print(f"\n===== KIỂM TRA {dataset_name} =====")

        if not os.path.isdir(dataset_path):
            print(f"Không tìm thấy thư mục: {dataset_path}")
            continue

        for class_name in ("cat", "dog"):

            class_path = os.path.join(dataset_path, class_name)

            if not os.path.isdir(class_path):
                print(f"Thiếu thư mục: {class_path}")
                continue

            files = sorted(os.listdir(class_path))

            for filename in files:
                file_path = os.path.join(class_path, filename)

                if not os.path.isfile(file_path):
                    continue

                if not filename.lower().endswith(VALID_EXTENSIONS):
                    continue

                total_images += 1

                # Kiểm tra ảnh có đọc được không
                if not check_image(file_path):
                    invalid_images.append(file_path)
                    continue

                valid_images[(dataset_name, class_name)] += 1

                # Phát hiện ảnh trùng lặp chính xác
                file_hash = calculate_hash(file_path)

                hash_map.setdefault(file_hash, []).append(
                    (dataset_name, class_name, file_path)
                )

    # Lấy các nhóm có ảnh trùng
    for file_hash, paths in hash_map.items():
        if len(paths) > 1:
            duplicate_images[file_hash] = paths

    print("\n========== KẾT QUẢ ==========")

    for dataset_name in DATASETS:
        for class_name in ("cat", "dog"):
            count = valid_images[(dataset_name, class_name)]
            print(f"{dataset_name} - {class_name}: {count} ảnh hợp lệ")

    print(f"\nTổng số tệp ảnh đã kiểm tra: {total_images}")
    print(f"Số ảnh lỗi: {len(invalid_images)}")
    print(f"Số nhóm ảnh trùng lặp: {len(duplicate_images)}")

    if invalid_images:
        print("\n===== DANH SÁCH ẢNH LỖI =====")
        for path in invalid_images:
            print(path)

    if duplicate_images:
        print("\n===== DANH SÁCH ẢNH TRÙNG =====")

        for paths in duplicate_images.values():
            print("\nNhóm ảnh trùng:")
            for dataset_name, class_name, path in paths:
                print(f"[{dataset_name}/{class_name}] {path}")

    print("\nĐã hoàn thành kiểm tra dữ liệu.")
    print("Lưu ý: Chương trình chỉ thống kê, không tự xóa ảnh.")


if __name__ == "__main__":
    scan_dataset()
