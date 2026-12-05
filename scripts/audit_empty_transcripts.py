import csv
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TRANSCRIPT_CSV = PROJECT / "experiments" / "results" / "transcripts" / "full_transcripts_summary.csv"
YAMNET_CSV = PROJECT / "experiments" / "results" / "audio_event_classification" / "yamnet_audio_event_results.csv"
OUT_DIR = PROJECT / "experiments" / "results" / "transcript_quality"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "empty_transcript_audit.csv"
OUT_SUMMARY = OUT_DIR / "empty_transcript_audit_summary.txt"

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

transcripts = read_csv(TRANSCRIPT_CSV)
yamnet = read_csv(YAMNET_CSV)
yamnet_by_id = {r["video_id"]: r for r in yamnet}
empty = [r for r in transcripts if r.get("status") == "EMPTY_TRANSCRIPT"]

fields = [
    "video_id", "split", "language", "language_probability",
    "audio_event_status", "speech_score", "music_score",
    "top_audio_events", "error", "manual_audio_type", "review_decision"
]
out_rows = []
status_counts = Counter()
split_counts = Counter()

for t in empty:
    y = yamnet_by_id.get(t["video_id"], {})
    event_status = y.get("audio_event_status", "NO_YAMNET_MATCH")
    status_counts[event_status] += 1
    split_counts[t.get("split", "UNKNOWN")] += 1

    if event_status == "MUSIC_LIKELY_REVIEW":
        decision = "LIKELY_NON_SPEECH_REVIEW"
    elif event_status == "SPEECH_LIKELY_REVIEW":
        decision = "POSSIBLE_ASR_MISS_REVIEW"
    else:
        decision = "MANUAL_REVIEW_REQUIRED"

    out_rows.append({
        "video_id": t.get("video_id", ""),
        "split": t.get("split", ""),
        "language": t.get("language", ""),
        "language_probability": t.get("language_probability", ""),
        "audio_event_status": event_status,
        "speech_score": y.get("speech_score", ""),
        "music_score": y.get("music_score", ""),
        "top_audio_events": y.get("top_audio_events", ""),
        "error": t.get("error", ""),
        "manual_audio_type": "",
        "review_decision": decision
    })

with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(out_rows)

lines = [
    "EMPTY TRANSCRIPT AUDIT",
    f"Total transcript records: {len(transcripts)}",
    f"Empty transcripts: {len(empty)}",
    f"Non-empty transcripts: {len(transcripts) - len(empty)}",
    "",
    "Empty transcript counts by split:"
]
lines += [f"  {k}: {v}" for k, v in sorted(split_counts.items())]
lines += ["", "YAMNet screening status among empty transcripts:"]
lines += [f"  {k}: {v}" for k, v in sorted(status_counts.items())]
lines += [
    "",
    "Interpretation: YAMNet categories are screening suggestions, not ground truth.",
    "Do not automatically discard empty transcripts or assume speech is absent.",
    f"Detailed review CSV: {OUT_CSV.relative_to(PROJECT)}"
]
OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
