
import json
import subprocess
import numpy as np
from pathlib import Path
from faster_whisper import WhisperModel

PROJECT = Path(__file__).resolve().parents[1]

FLAGGED_IDS = [
    "-uwwrPHYOTc",
    "0eZbbJc0tyhI",
    "0TkO7wkbaiRy",
]

AUDIO_DIRS = [
    PROJECT / "data" / "processed" / "audio" / "train",
    PROJECT / "data" / "processed" / "audio" / "val",
    PROJECT / "data" / "processed" / "audio" / "test",
]

OUTPUT_DIR = (
    PROJECT / "experiments" / "results" / "transcripts"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "flagged_transcript_retries.json"


def find_audio(video_id):
    for folder in AUDIO_DIRS:
        path = folder / f"{video_id}.wav"
        if path.exists():
            return path
    return None


def load_audio_ffmpeg(audio_path):
    command = [
        "ffmpeg",
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-ac", "1",
        "-ar", "16000",
        "pipe:1"
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True
    )

    audio = np.frombuffer(result.stdout, dtype=np.float32)

    if len(audio) == 0:
        raise ValueError("Decoded audio is empty")

    return audio


print("Loading Whisper Base on CPU...")

model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

results = []

for index, video_id in enumerate(FLAGGED_IDS, start=1):

    print(f"\nRetrying {index}/{len(FLAGGED_IDS)}: {video_id}")

    audio_path = find_audio(video_id)

    record = {
        "video_id": video_id,
        "audio_path": str(audio_path) if audio_path else None,
        "retry_settings": {
            "vad_filter": False,
            "beam_size": 5,
            "condition_on_previous_text": False
        },
        "status": "FAILED",
        "language": None,
        "language_probability": None,
        "text": "",
        "segments": [],
        "error": None
    }

    try:
        if audio_path is None:
            raise FileNotFoundError(
                f"Audio not found for {video_id}"
            )

        audio = load_audio_ffmpeg(audio_path)

        segments, info = model.transcribe(
            audio,
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False
        )

        segment_list = []

        for segment in segments:
            segment_list.append({
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip()
            })

        full_text = " ".join(
            s["text"] for s in segment_list
        ).strip()

        record["language"] = info.language
        record["language_probability"] = float(
            info.language_probability
        )
        record["text"] = full_text
        record["segments"] = segment_list
        record["status"] = (
            "SUCCESS" if full_text else "EMPTY_AFTER_RETRY"
        )

    except Exception as e:
        record["error"] = str(e)

    results.append(record)

    print("Status:", record["status"])
    print("Language:", record["language"])
    print("Text characters:", len(record["text"]))

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

print("\n========== RETRY SUMMARY ==========")
print("Total:", len(results))
print(
    "Successful:",
    sum(r["status"] == "SUCCESS" for r in results)
)
print(
    "Empty:",
    sum(r["status"] == "EMPTY_AFTER_RETRY" for r in results)
)
print(
    "Failed:",
    sum(r["status"] == "FAILED" for r in results)
)

print("\nSaved at:", OUTPUT_FILE)
