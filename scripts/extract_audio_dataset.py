
from pathlib import Path
import subprocess
import pandas as pd
import json

PROJECT = Path(__file__).resolve().parents[1]

AUDIT_FILE = (
    PROJECT / "experiments" / "results"
    / "audio_verification" / "audio_source_audit.csv"
)

OUTPUT_DIR = PROJECT / "data" / "processed" / "audio"

REPORT_DIR = (
    PROJECT / "experiments" / "results"
    / "audio_extraction"
)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not AUDIT_FILE.exists():
        raise FileNotFoundError(AUDIT_FILE)

    df = pd.read_csv(AUDIT_FILE)
    records = []

    for index, row in df.iterrows():

        video_id = str(row["video_id"])
        split = str(row["split"])

        source = Path(row["video_path"])
        destination_dir = OUTPUT_DIR / split
        destination_dir.mkdir(parents=True, exist_ok=True)

        destination = destination_dir / f"{video_id}.wav"

        record = {
            "video_id": video_id,
            "split": split,
            "source": str(source),
            "output": str(destination),
            "status": "FAILED",
            "error": None
        }

        try:
            command = [
                "ffmpeg",
                "-nostdin",
                "-y",
                "-v", "error",
                "-i", str(source),
                "-map", "0:a:0",
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                str(destination)
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=300
            )

            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip())

            if not destination.exists() or destination.stat().st_size == 0:
                raise RuntimeError("Output WAV missing or empty")

            record["status"] = "SUCCESS"

        except Exception as e:
            record["error"] = str(e)

        records.append(record)

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(df)}")

    results = pd.DataFrame(records)

    results.to_csv(
        REPORT_DIR / "audio_extraction_report.csv",
        index=False
    )

    summary = {
        "total_videos": int(len(results)),
        "successful": int((results["status"] == "SUCCESS").sum()),
        "failed": int((results["status"] == "FAILED").sum()),
        "sample_rate": 16000,
        "channels": 1,
        "format": "WAV PCM S16LE"
    }

    with open(
        REPORT_DIR / "audio_extraction_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n========== EXTRACTION SUMMARY ==========")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nAudio saved at:", OUTPUT_DIR)
    print("Reports saved at:", REPORT_DIR)


if __name__ == "__main__":
    main()
