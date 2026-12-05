
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

MANIFEST = PROJECT / "experiments/results/dataset_analysis/analyzed_manifest.csv"
FRAME_REPORT = PROJECT / "experiments/results/vision/frame_extraction_report.csv"

OUTPUT_DIR = PROJECT / "data/processed/vision"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

annotations = pd.read_csv(MANIFEST)
frames = pd.read_csv(FRAME_REPORT)

df = annotations.merge(
    frames[["video_id", "frame_path", "status"]],
    on="video_id",
    how="left",
    validate="one_to_one"
)

df["Visual Content"] = pd.to_numeric(
    df["Visual Content"], errors="coerce"
)

df["visual_label"] = df["Visual Content"]

df["frame_available"] = (
    df["status"].eq("SUCCESS") &
    df["frame_path"].fillna("").ne("")
)

# Retain all records in the audit
audit_columns = [
    "video_id",
    "folder_split",
    "Hate",
    "Visual Content",
    "visual_label",
    "frame_path",
    "frame_available"
]

df[audit_columns].to_csv(
    OUTPUT_DIR / "vision_dataset_full_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# Model-ready records
usable = df[
    df["frame_available"] &
    df["visual_label"].isin([0, 1])
].copy()

model_columns = [
    "video_id",
    "folder_split",
    "frame_path",
    "visual_label",
    "Hate"
]

usable[model_columns].to_csv(
    OUTPUT_DIR / "vision_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

for split in ["train", "val", "test"]:
    subset = usable[usable["folder_split"] == split]

    subset.to_csv(
        OUTPUT_DIR / f"vision_{split}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\nVISION DATASET PREPARATION COMPLETE")
print("=" * 45)

print("Total videos:", len(df))
print("Available frames:", int(df["frame_available"].sum()))
print("Usable samples:", len(usable))

print("\nVisual annotation distribution:")
print(usable["visual_label"].value_counts().sort_index())

print("\nSplit distribution:")
print(pd.crosstab(
    usable["folder_split"],
    usable["visual_label"]
))

print("\nSaved under:", OUTPUT_DIR)
