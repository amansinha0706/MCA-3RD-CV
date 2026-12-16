from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_SIZE = (32, 32)

def preprocess_image(image, size=IMAGE_SIZE):
    """Resize, convert to RGB, and apply CLAHE contrast normalization."""
    if image is None:
        raise ValueError("Could not read image.")
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    image = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return image

def _load_class_folders(root):
    root = Path(root)
    images, labels = [], []
    if not root.exists():
        return images, labels
    class_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    for class_dir in class_dirs:
        try:
            label = int(class_dir.name)
        except ValueError:
            continue
        for path in class_dir.rglob("*"):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".ppm", ".bmp"}:
                continue
            img = cv2.imread(str(path))
            if img is None:
                continue
            images.append(preprocess_image(img))
            labels.append(label)
    return images, labels

def _load_official_test_csv(test_root):
    """Read official GTSRB Test/GT-final_test.csv when present."""
    test_root = Path(test_root)
    csv_path = test_root / "GT-final_test.csv"
    if not csv_path.exists():
        return [], []
    df = pd.read_csv(csv_path, sep=";")
    images, labels = [], []
    for _, row in df.iterrows():
        path = test_root / str(row["Filename"])
        img = cv2.imread(str(path))
        if img is not None:
            images.append(preprocess_image(img))
            labels.append(int(row["ClassId"]))
    return images, labels

def load_dataset(data_dir="dataset", test_size=0.2, random_state=42):
    """
    Load GTSRB class-folder dataset.
    If dataset/Test has class folders or official GT-final_test.csv, use it.
    Otherwise split Train into train/validation.
    """
    base = Path(data_dir)
    train_images, train_labels = _load_class_folders(base / "Train")
    if not train_images:
        raise FileNotFoundError(
            f"No class-folder images found in {base / 'Train'}. "
            "Expected Train/00000/*.ppm, Train/00001/*.ppm, etc."
        )

    test_images, test_labels = _load_class_folders(base / "Test")
    if not test_images:
        test_images, test_labels = _load_official_test_csv(base / "Test")

    X = np.asarray(train_images, dtype=np.uint8)
    y = np.asarray(train_labels, dtype=np.int64)

    if test_images:
        X_test = np.asarray(test_images, dtype=np.uint8)
        y_test = np.asarray(test_labels, dtype=np.int64)
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        X_test, y_test = X_val.copy(), y_val.copy()

    return X_train, y_train, X_val, y_val, X_test, y_test
