
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

# Input files
MANIFEST_PATH = PROJECT / "experiments/results/dataset_analysis/analyzed_manifest.csv"
TRANSCRIPT_PATH = PROJECT / "experiments/results/transcripts/full_transcripts.jsonl"
AUDIO_PATH = PROJECT / "experiments/results/audio_event_classification/yamnet_audio_event_results.csv"

TEXT_MODEL_PATH = PROJECT / "experiments/checkpoints/text/tfidf_logistic_text.joblib"

VISION_MODEL_PATH = PROJECT / "experiments/checkpoints/vision/mobilenetv3_logistic_vision.joblib"
VISION_EMBEDDINGS_PATH = PROJECT / "experiments/results/vision/mobilenetv3_video_embeddings.npz"
VISION_MANIFEST_PATH = PROJECT / "experiments/results/vision/mobilenetv3_video_manifest.csv"

OUTPUT_DIR = PROJECT / "experiments/results/fusion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("LIVERA MULTIMODAL FUSION ENGINE")
print("=" * 60)

# --------------------------------------------------
# 1. Load master video manifest
# --------------------------------------------------

master = pd.read_csv(MANIFEST_PATH)
master["video_id"] = master["video_id"].astype(str)

if master["video_id"].duplicated().any():
    raise ValueError("Duplicate video IDs in master manifest.")

print("\nMaster videos:", len(master))

# --------------------------------------------------
# 2. Load transcript records and text classifier
# --------------------------------------------------

transcripts = pd.read_json(
    TRANSCRIPT_PATH,
    lines=True
)

transcripts["video_id"] = transcripts["video_id"].astype(str)

if transcripts["video_id"].duplicated().any():
    raise ValueError("Duplicate transcript video IDs.")

text_model = joblib.load(TEXT_MODEL_PATH)

transcripts["text"] = transcripts["text"].fillna("").astype(str).str.strip()

transcripts["transcript_available"] = (
    transcripts["text"].ne("")
)

transcripts["text_prediction"] = pd.Series(
    pd.NA, index=transcripts.index, dtype="Int64"
)

transcripts["text_positive_score"] = np.nan

available = transcripts["transcript_available"]

if available.any():
    texts = transcripts.loc[available, "text"]

    predictions = text_model.predict(texts)
    probabilities = text_model.predict_proba(texts)

    positive_class_index = list(
        text_model.classes_
    ).index(1)

    transcripts.loc[
        available, "text_prediction"
    ] = predictions.astype(int)

    transcripts.loc[
        available, "text_positive_score"
    ] = probabilities[:, positive_class_index]

transcripts["text_analysis_status"] = np.where(
    available,
    "ANALYZED",
    "NO_TRANSCRIPT_AVAILABLE"
)

text_results = transcripts[
    [
        "video_id",
        "language",
        "language_probability",
        "transcript_available",
        "text",
        "text_prediction",
        "text_positive_score",
        "text_analysis_status"
    ]
].copy()

print("Text records:", len(text_results))
print(
    "Transcripts available:",
    int(text_results["transcript_available"].sum())
)

# --------------------------------------------------
# 3. Load YAMNet audio event screening results
# --------------------------------------------------

audio = pd.read_csv(AUDIO_PATH)
audio["video_id"] = audio["video_id"].astype(str)

if audio["video_id"].duplicated().any():
    raise ValueError("Duplicate YAMNet video IDs.")

audio_columns = [
    "video_id",
    "speech_score",
    "music_score",
    "top_audio_events",
    "audio_event_status"
]

audio_results = audio[audio_columns].copy()

audio_results["audio_analysis_status"] = np.where(
    audio_results["audio_event_status"].notna(),
    "SCREENING_AVAILABLE",
    "SCREENING_UNAVAILABLE"
)

print("\nAudio screening records:", len(audio_results))

# --------------------------------------------------
# 4. Load MobileNetV3 video embeddings and classifier
# --------------------------------------------------

embedding_data = np.load(VISION_EMBEDDINGS_PATH)
video_embeddings = embedding_data["embeddings"]

vision_manifest = pd.read_csv(VISION_MANIFEST_PATH)
vision_manifest["video_id"] = (
    vision_manifest["video_id"].astype(str)
)

if len(vision_manifest) != len(video_embeddings):
    raise ValueError(
        "Vision manifest and embedding count mismatch."
    )

if vision_manifest["video_id"].duplicated().any():
    raise ValueError("Duplicate video IDs in vision manifest.")

vision_model = joblib.load(VISION_MODEL_PATH)

vision_predictions = vision_model.predict(
    video_embeddings
)

vision_probabilities = vision_model.predict_proba(
    video_embeddings
)

positive_class_index = list(
    vision_model.classes_
).index(1)

vision_results = vision_manifest.copy()

vision_results["visual_prediction"] = (
    vision_predictions.astype(int)
)

vision_results["visual_positive_score"] = (
    vision_probabilities[:, positive_class_index]
)

vision_results["visual_analysis_status"] = "ANALYZED"

vision_results = vision_results[
    [
        "video_id",
        "visual_prediction",
        "visual_positive_score",
        "visual_analysis_status"
    ]
]

print("Visual records:", len(vision_results))

# --------------------------------------------------
# 5. Merge all modality outputs
# --------------------------------------------------

fusion = master[
    [
        "video_id",
        "folder_split",
        "Hate",
        "Textual Content",
        "Visual Content",
        "Audio Content"
    ]
].copy()

fusion = fusion.merge(
    text_results,
    on="video_id",
    how="left",
    validate="one_to_one"
)

fusion = fusion.merge(
    audio_results,
    on="video_id",
    how="left",
    validate="one_to_one"
)

fusion = fusion.merge(
    vision_results,
    on="video_id",
    how="left",
    validate="one_to_one"
)

# --------------------------------------------------
# 6. Add modality availability and review flags
# --------------------------------------------------

fusion["text_analysis_status"] = (
    fusion["text_analysis_status"].fillna(
        "NO_TRANSCRIPT_RECORD"
    )
)

fusion["audio_analysis_status"] = (
    fusion["audio_analysis_status"].fillna(
        "NO_AUDIO_SCREENING_RECORD"
    )
)

fusion["visual_analysis_status"] = (
    fusion["visual_analysis_status"].fillna(
        "NO_VISUAL_PREDICTION"
    )
)

fusion["review_required"] = (
    ~fusion["transcript_available"].fillna(False)
    | fusion["audio_event_status"].isna()
    | fusion["visual_prediction"].isna()
)

# These are evidence-availability fields, not hate scores.
fusion["available_modalities"] = fusion.apply(
    lambda row: ",".join([
        name for name, available in [
            ("audio", row["audio_analysis_status"] == "SCREENING_AVAILABLE"),
            ("text", row["text_analysis_status"] == "ANALYZED"),
            ("visual", row["visual_analysis_status"] == "ANALYZED")
        ] if available
    ]),
    axis=1
)

# --------------------------------------------------
# 7. Save unified CSV
# --------------------------------------------------

csv_path = OUTPUT_DIR / "livera_multimodal_report.csv"

fusion.to_csv(
    csv_path,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 8. Save JSON report
# --------------------------------------------------

json_path = OUTPUT_DIR / "livera_multimodal_report.json"

# Convert pandas missing values to JSON null
json_records = json.loads(
    fusion.to_json(
        orient="records",
        force_ascii=False
    )
)

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(
        json_records,
        f,
        indent=2,
        ensure_ascii=False
    )

# --------------------------------------------------
# 9. Generate summary
# --------------------------------------------------

summary = {
    "system": "LIVERA",
    "analysis_type": "Recorded video multimodal analysis",
    "total_videos": int(len(fusion)),
    "audio_screening_available": int(
        fusion["audio_analysis_status"].eq(
            "SCREENING_AVAILABLE"
        ).sum()
    ),
    "transcripts_available": int(
        fusion["transcript_available"].fillna(False).sum()
    ),
    "visual_predictions_available": int(
        fusion["visual_prediction"].notna().sum()
    ),
    "review_required": int(
        fusion["review_required"].sum()
    ),
    "text_predictions": {
        str(k): int(v)
        for k, v in fusion["text_prediction"]
        .dropna().value_counts().items()
    },
    "visual_predictions": {
        str(k): int(v)
        for k, v in fusion["visual_prediction"]
        .dropna().value_counts().items()
    },
    "audio_screening_status": {
        str(k): int(v)
        for k, v in fusion["audio_event_status"]
        .fillna("UNAVAILABLE").value_counts().items()
    },
    "split_distribution": {
        str(k): int(v)
        for k, v in fusion["folder_split"]
        .value_counts().items()
    },
    "interpretation": (
        "Modality outputs are independent. Text and visual "
        "predictions target their respective dataset annotations. "
        "YAMNet outputs are audio-event screening results. "
        "No combined hate score is generated."
    )
}

summary_path = OUTPUT_DIR / "fusion_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# --------------------------------------------------
# 10. Display completion report
# --------------------------------------------------

print("\n" + "=" * 60)
print("LIVERA MULTIMODAL FUSION COMPLETE")
print("=" * 60)

print("Total videos:", len(fusion))

print("\nModality coverage:")
print("Audio screening:", summary["audio_screening_available"])
print("Transcripts:", summary["transcripts_available"])
print("Visual predictions:", summary["visual_predictions_available"])

print("\nText predictions:")
print(fusion["text_prediction"].value_counts(dropna=False))

print("\nVisual predictions:")
print(fusion["visual_prediction"].value_counts(dropna=False))

print("\nReview required:", summary["review_required"])

print("\nOUTPUT FILES")
print(csv_path)
print(json_path)
print(summary_path)
