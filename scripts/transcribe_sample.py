
from pathlib import Path
import subprocess
import json
import numpy as np
from faster_whisper import WhisperModel

PROJECT = Path(__file__).resolve().parents[1]

AUDIO_ROOT = PROJECT / "data" / "processed" / "audio"

OUTPUT_DIR = (
    PROJECT / "experiments" / "results"
    / "transcripts"
)

SPLITS = ["train", "val", "test"]
SAMPLE_COUNT = 10


def decode_audio(path):
    command = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", "16000",
        "pipe:1"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=True,
        timeout=180
    )

    return np.frombuffer(
        result.stdout, dtype=np.float32
    ).copy()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = []

    for split in SPLITS:
        folder = AUDIO_ROOT / split

        if folder.exists():
            audio_files.extend(sorted(folder.glob("*.wav")))

    if not audio_files:
        raise FileNotFoundError(
            f"No WAV files found under {AUDIO_ROOT}"
        )

    audio_files = audio_files[:SAMPLE_COUNT]

    print("Loading Whisper Base on CPU...")

    model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )

    results = []

    for index, audio_path in enumerate(audio_files, 1):
        print(
            f"\nTranscribing {index}/{len(audio_files)}: "
            f"{audio_path.stem}"
        )

        record = {
            "video_id": audio_path.stem,
            "audio_path": str(audio_path),
            "status": "FAILED",
            "language": None,
            "language_probability": None,
            "text": "",
            "segments": [],
            "error": None
        }

        try:
            audio = decode_audio(audio_path)

            segments, info = model.transcribe(
                audio,
                beam_size=1,
                vad_filter=True
            )

            segment_list = []

            for segment in segments:
                segment_list.append({
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "text": segment.text.strip()
                })

            record["language"] = info.language
            record["language_probability"] = (
                info.language_probability
            )
            record["segments"] = segment_list
            record["text"] = " ".join(
                s["text"] for s in segment_list
            )
            record["status"] = "SUCCESS"

        except Exception as e:
            record["error"] = str(e)

        results.append(record)

    output_file = OUTPUT_DIR / "sample_transcripts.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    successful = sum(
        r["status"] == "SUCCESS" for r in results
    )

    print("\n========== TRANSCRIPTION SUMMARY ==========")
    print("Total attempted:", len(results))
    print("Successful:", successful)
    print("Failed:", len(results) - successful)

    print("\nDetected languages:")

    for language in sorted({
        r["language"] for r in results
        if r["language"]
    }):
        count = sum(
            r["language"] == language for r in results
        )
        print(language, count)

    print("\nSaved at:", output_file)


if __name__ == "__main__":
    main()
