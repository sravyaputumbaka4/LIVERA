
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data/processed/vision"
RESULT_DIR = PROJECT / "experiments/results/vision"
MODEL_DIR = PROJECT / "experiments/checkpoints/vision"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def extract_hog(image_path):
    image = Image.open(image_path).convert("L").resize((128, 128))
    image = np.asarray(image, dtype=np.float32) / 255.0

    gx = np.zeros_like(image)
    gy = np.zeros_like(image)

    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]

    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx) * (180.0 / np.pi)
    orientation %= 180.0

    cell_size = 8
    bins = 9
    cell_histograms = np.zeros((16, 16, bins), dtype=np.float32)

    bin_width = 180.0 / bins

    for y in range(16):
        for x in range(16):
            ys = slice(y * cell_size, (y + 1) * cell_size)
            xs = slice(x * cell_size, (x + 1) * cell_size)

            cell_mag = magnitude[ys, xs].ravel()
            cell_ori = orientation[ys, xs].ravel()

            bin_indices = np.floor(
                cell_ori / bin_width
            ).astype(int) % bins

            cell_histograms[y, x] = np.bincount(
                bin_indices,
                weights=cell_mag,
                minlength=bins
            )

    features = []

    for y in range(15):
        for x in range(15):
            block = cell_histograms[
                y:y+2, x:x+2, :
            ].ravel()

            block /= np.sqrt(np.sum(block**2) + 1e-6)
            features.extend(block)

    return np.asarray(features, dtype=np.float32)


def load_split(split):
    df = pd.read_csv(DATA_DIR / f"vision_{split}.csv")

    features = np.stack([
        extract_hog(path)
        for path in df["frame_path"]
    ])

    labels = df["visual_label"].astype(int).to_numpy()

    return df, features, labels


print("Extracting visual features...")

train_df, X_train, y_train = load_split("train")
val_df, X_val, y_val = load_split("val")
test_df, X_test, y_test = load_split("test")

print("Train features:", X_train.shape)
print("Validation features:", X_val.shape)
print("Test features:", X_test.shape)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LinearSVC(
        class_weight="balanced",
        C=0.1,
        random_state=42,
        max_iter=10000
    ))
])

print("\nTraining HOG + Linear SVM...")
model.fit(X_train, y_train)


def evaluate(name, X, y):
    predictions = model.predict(X)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y,
            predictions,
            average="binary",
            zero_division=0
        )
    )

    results = {
        "split": name,
        "samples": len(y),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=[0, 1]
        ).tolist()
    }

    print(f"\n{name.upper()} RESULTS")
    print(classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["No visual content", "Visual content"],
        zero_division=0
    ))
    print("Confusion matrix:")
    print(results["confusion_matrix"])

    return results


val_results = evaluate("validation", X_val, y_val)
test_results = evaluate("test", X_test, y_test)

joblib.dump(
    model,
    MODEL_DIR / "hog_linear_svm_vision.joblib"
)

results = {
    "model": "HOG + Linear SVM",
    "target": "Visual Content",
    "training_samples": len(y_train),
    "validation": val_results,
    "test": test_results
}

with open(
    RESULT_DIR / "vision_baseline_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nMODEL SAVED:")
print("experiments/checkpoints/vision/hog_linear_svm_vision.joblib")

print("\nRESULTS SAVED:")
print("experiments/results/vision/vision_baseline_results.json")
