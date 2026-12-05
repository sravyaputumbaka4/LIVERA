
import json
import csv
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT
    / "experiments"
    / "results"
    / "transcripts"
    / "sample_transcripts.json"
)

OUTPUT_DIR = (
    PROJECT
    / "experiments"
    / "results"
    / "transcript_quality"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = OUTPUT_DIR / "sample_transcript_quality.csv"
SUMMARY_FILE = OUTPUT_DIR / "sample_transcript_quality_summary.json"

LANGUAGE_CONFIDENCE_THRESHOLD = 0.60


# --------------------------------------------------
# LOAD TRANSCRIPTS
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Transcript file not found: {INPUT_FILE}"
    )

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    records = json.load(f)

if not isinstance(records, list):
    raise ValueError("Expected a JSON list of transcript records.")


# --------------------------------------------------
# QUALITY AUDIT
# --------------------------------------------------

report = []

for item in records:

    video_id = item.get("video_id", "")
    text = (item.get("text") or "").strip()
    segments = item.get("segments") or []

    status = item.get("status", "UNKNOWN")
    error = item.get("error")

    language = item.get("language")
    probability = item.get("language_probability")

    # Validate timestamps
    invalid_timestamps = 0

    for segment in segments:
        try:
            start = float(segment["start"])
            end = float(segment["end"])

            if start < 0 or end <= start:
                invalid_timestamps += 1

        except (KeyError, TypeError, ValueError):
            invalid_timestamps += 1

    # Calculate transcript quality flags
    if status != "SUCCESS" or error:
        quality_status = "TRANSCRIPTION_ERROR"
        reason = "Processing failed or returned an error"

    elif not text or len(segments) == 0:
        quality_status = "EMPTY_TRANSCRIPT"
        reason = "No usable transcript text or segments"

    elif (
        probability is not None
        and probability < LANGUAGE_CONFIDENCE_THRESHOLD
    ):
        quality_status = "LOW_LANGUAGE_CONFIDENCE"
        reason = "Language confidence below 0.60"

    else:
        quality_status = "TRANSCRIBED_REVIEW_REQUIRED"
        reason = "Transcript available; accuracy not independently verified"

    if invalid_timestamps > 0:
        reason += "; invalid segment timestamps detected"

    report.append({
        "video_id": video_id,
        "quality_status": quality_status,
        "language": language,
        "language_probability": probability,
        "transcript_characters": len(text),
        "segment_count": len(segments),
        "invalid_timestamps": invalid_timestamps,
        "review_reason": reason,
        "error": error
    })


# --------------------------------------------------
# SAVE CSV REPORT
# --------------------------------------------------

fieldnames = [
    "video_id",
    "quality_status",
    "language",
    "language_probability",
    "transcript_characters",
    "segment_count",
    "invalid_timestamps",
    "review_reason",
    "error"
]

with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(f, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(report)


# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

summary = {
    "total_records": len(report),
    "quality_status_counts": {},
    "empty_transcripts": [],
    "low_confidence_transcripts": [],
    "invalid_timestamp_records": []
}

for row in report:

    category = row["quality_status"]

    summary["quality_status_counts"][category] = (
        summary["quality_status_counts"].get(category, 0) + 1
    )

    if category == "EMPTY_TRANSCRIPT":
        summary["empty_transcripts"].append(row["video_id"])

    if category == "LOW_LANGUAGE_CONFIDENCE":
        summary["low_confidence_transcripts"].append(row["video_id"])

    if row["invalid_timestamps"] > 0:
        summary["invalid_timestamp_records"].append(row["video_id"])


with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n========== TRANSCRIPT QUALITY AUDIT ==========")

print("Total records:", summary["total_records"])

for category, count in summary["quality_status_counts"].items():
    print(f"{category}: {count}")

print("\nEmpty transcripts:", summary["empty_transcripts"])

print(
    "Low-confidence transcripts:",
    summary["low_confidence_transcripts"]
)

print(
    "Invalid timestamp records:",
    summary["invalid_timestamp_records"]
)

print("\nReports saved to:")
print(CSV_FILE)
print(SUMMARY_FILE)
