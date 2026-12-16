import cv2
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score
from src.classical import extract_features

def make_corruption(images, kind):
    out = []
    for rgb in images:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if kind == "blur":
            changed = cv2.GaussianBlur(bgr, (7, 7), 2)
        elif kind == "brightness":
            changed = cv2.convertScaleAbs(bgr, alpha=1.0, beta=55)
        elif kind == "noise":
            noise = np.random.normal(0, 20, bgr.shape).astype(np.int16)
            changed = np.clip(bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        else:
            changed = bgr
        out.append(cv2.cvtColor(changed, cv2.COLOR_BGR2RGB))
    return np.asarray(out, dtype=np.uint8)

def run_classical_robustness(models, X_test, y_test, output_dir="results"):
    import pandas as pd
    import matplotlib.pyplot as plt
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    rows = []
    for corruption in ["clean", "blur", "brightness", "noise"]:
        X = X_test if corruption == "clean" else make_corruption(X_test, corruption)
        for name, model in models.items():
            feats = extract_features(X, name == "hog_colour_svm")
            pred = model.predict(feats)
            rows.append({"condition": corruption, "model": name,
                         "accuracy": accuracy_score(y_test, pred)})
    df = pd.DataFrame(rows)
    df.to_csv(Path(output_dir) / "robustness_results.csv", index=False)
    pivot = df.pivot(index="condition", columns="model", values="accuracy")
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.0); ax.set_title("Robustness Comparison")
    ax.legend(loc="best"); ax.figure.tight_layout()
    ax.figure.savefig(Path(output_dir) / "robustness_comparison.png", dpi=140)
    plt.close(ax.figure)
    return df
