
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT / "data/processed/vision"
RESULT_DIR = PROJECT / "experiments/results/vision"
MODEL_DIR = PROJECT / "experiments/checkpoints/vision"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load video embeddings and their manifest
data = np.load(
    RESULT_DIR / "mobilenetv3_video_embeddings.npz"
)

X = data["embeddings"]

manifest = pd.read_csv(
    RESULT_DIR / "mobilenetv3_video_manifest.csv"
)

# Load official labels
labels = pd.read_csv(
    DATA_DIR / "vision_dataset.csv"
)

labels["video_id"] = labels["video_id"].astype(str)
manifest["video_id"] = manifest["video_id"].astype(str)

df = manifest.merge(
    labels[["video_id", "visual_label"]],
    on="video_id",
    how="left",
    validate="one_to_one"
)

if df["visual_label"].isna().any():
    raise ValueError("Missing visual labels detected.")

if len(df) != len(X):
    raise ValueError("Embedding and manifest size mismatch.")

if df["video_id"].duplicated().any():
    raise ValueError("Duplicate video IDs detected.")

if not df["split"].equals(
    labels.set_index("video_id")
    .loc[df["video_id"], "folder_split"]
    .reset_index(drop=True)
):
    raise ValueError("Official split mismatch detected.")

y = df["visual_label"].astype(int).to_numpy()
splits = df["split"].to_numpy()

train_idx = np.where(splits == "train")[0]
val_idx = np.where(splits == "val")[0]
test_idx = np.where(splits == "test")[0]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("DATASET CHECK")
print("=" * 40)
print("Embedding shape:", X.shape)
print("Train:", X_train.shape, np.bincount(y_train))
print("Validation:", X_val.shape, np.bincount(y_val))
print("Test:", X_test.shape, np.bincount(y_test))

# Train classifier
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        C=0.1,
        max_iter=2000,
        random_state=42
    ))
])

print("\nTraining MobileNetV3 + Logistic Regression...")
model.fit(X_train, y_train)


def evaluate(name, features, targets):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            targets,
            predictions,
            average="binary",
            zero_division=0
        )
    )

    results = {
        "split": name,
        "samples": len(targets),
        "accuracy": float(
            accuracy_score(targets, predictions)
        ),
        "positive_precision": float(precision),
        "positive_recall": float(recall),
        "positive_f1": float(f1),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=[0, 1]
        ).tolist()
    }

    if len(np.unique(targets)) == 2:
        results["roc_auc"] = float(
            roc_auc_score(targets, probabilities)
        )

    print(f"\n{name.upper()} RESULTS")
    print(classification_report(
        targets,
        predictions,
        labels=[0, 1],
        target_names=["No visual content", "Visual content"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(results["confusion_matrix"])

    return results


val_results = evaluate(
    "validation",
    X_val,
    y_val
)

test_results = evaluate(
    "test",
    X_test,
    y_test
)

# Save trained model
model_path = MODEL_DIR / "mobilenetv3_logistic_vision.joblib"
joblib.dump(model, model_path)

results = {
    "model": "MobileNetV3-Small + Mean Pooling + Logistic Regression",
    "target": "Visual Content",
    "embedding_dimension": int(X.shape[1]),
    "frames_per_video": 5,
    "training_samples": len(train_idx),
    "validation": val_results,
    "test": test_results
}

with open(
    RESULT_DIR / "mobilenetv3_vision_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=4)

print("\nMODEL SAVED:")
print(model_path)

print("\nRESULTS SAVED:")
print(RESULT_DIR / "mobilenetv3_vision_results.json")
