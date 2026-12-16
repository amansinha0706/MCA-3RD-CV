import time
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib

def extract_features(images, use_colour=False):
    """Extract HOG descriptors; optionally append compact HSV red/blue histograms."""
    rows = []
    for image in images:
        rgb = image
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h = hog(
            gray, orientations=9, pixels_per_cell=(4, 4),
            cells_per_block=(2, 2), block_norm="L2-Hys",
            feature_vector=True
        )
        if use_colour:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            # Red wraps around hue; blue occupies a separate hue interval.
            red1 = cv2.inRange(hsv, (0, 70, 40), (10, 255, 255))
            red2 = cv2.inRange(hsv, (170, 70, 40), (180, 255, 255))
            red = cv2.bitwise_or(red1, red2)
            blue = cv2.inRange(hsv, (90, 60, 40), (140, 255, 255))
            colour = []
            for mask in (red, blue):
                hist = cv2.calcHist([hsv], [0, 1], mask, [12, 8], [0, 180, 0, 256])
                hist = cv2.normalize(hist, None).flatten()
                colour.extend(hist.tolist())
            h = np.concatenate([h, np.asarray(colour, dtype=np.float32)])
        rows.append(h)
    return np.asarray(rows, dtype=np.float32)

def train_classical(X_train, y_train):
    print("Extracting HOG features...")
    t0 = time.perf_counter()
    hog_train = extract_features(X_train, False)
    hog_colour_train = extract_features(X_train, True)
    print(f"Feature extraction: {time.perf_counter()-t0:.1f}s")

    models = {
        "hog_svm": make_pipeline(StandardScaler(), LinearSVC(C=2.0, class_weight="balanced", max_iter=8000)),
        "hog_knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)),
        "hog_colour_svm": make_pipeline(StandardScaler(), LinearSVC(C=2.0, class_weight="balanced", max_iter=8000)),
    }
    models["hog_svm"].fit(hog_train, y_train)
    models["hog_knn"].fit(hog_train, y_train)
    models["hog_colour_svm"].fit(hog_colour_train, y_train)
    return models

def evaluate_classical(models, X_test, y_test, output_dir="results"):
    from pathlib import Path
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib.pyplot as plt
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    rows = []
    for name, model in models.items():
        use_colour = name == "hog_colour_svm"
        feats = extract_features(X_test, use_colour)
        t0 = time.perf_counter()
        pred = model.predict(feats)
        elapsed = time.perf_counter() - t0
        acc = accuracy_score(y_test, pred)
        rows.append({"model": name, "accuracy": acc, "prediction_seconds": elapsed,
                     "milliseconds_per_image": 1000*elapsed/max(1, len(y_test))})
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix - {name}")
        fig.tight_layout()
        fig.savefig(Path(output_dir) / f"{name}_confusion_matrix.png", dpi=140)
        plt.close(fig)
        with open(Path(output_dir) / f"{name}_report.txt", "w") as f:
            f.write(classification_report(y_test, pred, zero_division=0))
        print(f"{name}: accuracy={acc:.4f}, prediction={elapsed:.2f}s")
    return rows

def save_classical(models, output_dir="models"):
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, Path(output_dir) / f"{name}.joblib")
