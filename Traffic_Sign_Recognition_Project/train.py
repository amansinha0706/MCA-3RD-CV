import argparse
import json
from pathlib import Path
import pandas as pd
from src.data import load_dataset
from src.classical import train_classical, evaluate_classical, save_classical
from src.cnn import train_cnn, evaluate_cnn
from src.robustness import run_classical_robustness

def main():
    parser = argparse.ArgumentParser(description="Train Traffic Sign Recognition models.")
    parser.add_argument("--data", default="dataset")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="Optional per-class cap for quick testing; 0 means no cap.")
    args = parser.parse_args()

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(args.data)
    if args.limit > 0:
        import numpy as np
        rng = np.random.default_rng(42)
        chosen = []
        for cls in np.unique(y_train):
            idx = np.where(y_train == cls)[0]
            chosen.extend(rng.choice(idx, min(args.limit, len(idx)), replace=False))
        chosen = np.asarray(chosen)
        X_train, y_train = X_train[chosen], y_train[chosen]
    print(f"Train: {len(y_train)} | Validation: {len(y_val)} | Test: {len(y_test)}")
    Path("models").mkdir(exist_ok=True); Path("results").mkdir(exist_ok=True)

    classical = train_classical(X_train, y_train)
    save_classical(classical)
    rows = evaluate_classical(classical, X_test, y_test)
    robust = run_classical_robustness(classical, X_test, y_test)

    train_cnn(X_train, y_train, X_val, y_val, epochs=args.epochs)
    cnn_row = evaluate_cnn(X_test, y_test)
    rows.append(cnn_row)

    df = pd.DataFrame(rows)
    df.to_csv("results/model_comparison.csv", index=False)
    with open("results/summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\nModel comparison:")
    print(df.to_string(index=False))
    print("\nSaved models/ and results/")

if __name__ == "__main__":
    main()
