
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

MANIFEST = PROJECT / "experiments/results/dataset_analysis/analyzed_manifest.csv"
TRANSCRIPTS = PROJECT / "experiments/results/transcripts/full_transcripts.jsonl"

OUTPUT_DIR = PROJECT / "data/processed/text"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load official annotations
annotations = pd.read_csv(MANIFEST)

# Load Whisper transcripts
records = []

with open(TRANSCRIPTS, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

transcripts = pd.DataFrame(records)

# Keep only required transcript fields
transcripts = transcripts[
    ["video_id", "status", "language", "language_probability", "text"]
]

# Merge without changing official splits
df = annotations.merge(
    transcripts,
    on="video_id",
    how="left",
    validate="one_to_one"
)

# Normalize labels
df["Hate"] = pd.to_numeric(df["Hate"], errors="coerce")
df["Textual Content"] = pd.to_numeric(
    df["Textual Content"], errors="coerce"
)

df["text"] = df["text"].fillna("").astype(str).str.strip()

# Mark transcript availability
df["transcript_available"] = df["text"].ne("")

# Text branch target: modality-specific annotation
df["text_label"] = df["Textual Content"]

# Keep only usable transcripts for text-model experiments
usable = df[
    (df["transcript_available"]) &
    (df["text_label"].notna()) &
    (df["Hate"].notna())
].copy()

# Save full audit dataset, including empty transcripts
audit_columns = [
    "video_id", "folder_split", "Hate",
    "Textual Content", "text_label",
    "status", "language", "language_probability",
    "transcript_available", "text"
]

df[audit_columns].to_csv(
    OUTPUT_DIR / "text_dataset_full_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save model-ready data
model_columns = [
    "video_id", "folder_split", "text",
    "text_label", "Hate", "language",
    "language_probability"
]

usable[model_columns].to_csv(
    OUTPUT_DIR / "text_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

# Save official splits separately
for split in ["train", "val", "test"]:
    subset = usable[usable["folder_split"] == split]
    subset.to_csv(
        OUTPUT_DIR / f"text_{split}.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\nTEXT DATASET PREPARATION COMPLETE")
print("=" * 45)

print("Total videos:", len(df))
print("Available transcripts:", int(df["transcript_available"].sum()))
print("Empty transcripts:", int((~df["transcript_available"]).sum()))
print("Usable text samples:", len(usable))

print("\nText modality label distribution:")
print(usable["text_label"].value_counts().sort_index())

print("\nOfficial split distribution:")
print(pd.crosstab(usable["folder_split"], usable["text_label"]))

print("\nSaved files:")
print("data/processed/text/text_dataset.csv")
print("data/processed/text/text_train.csv")
print("data/processed/text/text_val.csv")
print("data/processed/text/text_test.csv")
print("data/processed/text/text_dataset_full_audit.csv")
