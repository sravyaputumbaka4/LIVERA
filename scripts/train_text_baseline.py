
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data/processed/text"
RESULT_DIR = PROJECT / "experiments/results/text"
MODEL_DIR = PROJECT / "experiments/checkpoints/text"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load official splits
train = pd.read_csv(DATA_DIR / "text_train.csv")
val = pd.read_csv(DATA_DIR / "text_val.csv")
test = pd.read_csv(DATA_DIR / "text_test.csv")

def clean_data(df):
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["text_label"] = pd.to_numeric(
        df["text_label"], errors="coerce"
    )
    return df[
        df["text"].str.strip().ne("") &
        df["text_label"].isin([0, 1])
    ]

train = clean_data(train)
val = clean_data(val)
test = clean_data(test)

X_train = train["text"]
y_train = train["text_label"].astype(int)

X_val = val["text"]
y_val = val["text_label"].astype(int)

X_test = test["text"]
y_test = test["text_label"].astype(int)

# Word + character TF-IDF features
features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=30000,
        sublinear_tf=True,
        min_df=2
    )),
    ("char", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=30000,
        sublinear_tf=True,
        min_df=2
    ))
])

model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        C=1.0,
        random_state=42
    ))
])

print("Training TF-IDF + Logistic Regression...")
model.fit(X_train, y_train)

def evaluate(name, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, average="binary", zero_division=0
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

    if len(set(y)) == 2:
        results["roc_auc"] = float(
            roc_auc_score(y, probabilities)
        )

    print(f"\n{name.upper()} RESULTS")
    print(classification_report(
        y, predictions,
        labels=[0, 1],
        target_names=["No textual content", "Textual content"],
        zero_division=0
    ))
    print("Confusion matrix:")
    print(results["confusion_matrix"])

    return results

# Validation is for development; test is final evaluation
val_results = evaluate("validation", X_val, y_val)
test_results = evaluate("test", X_test, y_test)

# Save model and results
joblib.dump(
    model,
    MODEL_DIR / "tfidf_logistic_text.joblib"
)

all_results = {
    "model": "TF-IDF + Logistic Regression",
    "target": "Textual Content",
    "training_samples": len(train),
    "validation": val_results,
    "test": test_results
}

with open(
    RESULT_DIR / "text_baseline_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(all_results, f, indent=4)

print("\nMODEL SAVED:")
print("experiments/checkpoints/text/tfidf_logistic_text.joblib")
print("\nRESULTS SAVED:")
print("experiments/results/text/text_baseline_results.json")
