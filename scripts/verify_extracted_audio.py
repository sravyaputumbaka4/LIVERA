
from pathlib import Path
import subprocess
import pandas as pd
import json

PROJECT = Path(__file__).resolve().parents[1]

AUDIO_ROOT = PROJECT / "data" / "processed" / "audio"

SOURCE_AUDIT = (
    PROJECT / "experiments" / "results"
    / "audio_verification" / "audio_source_audit.csv"
)

OUTPUT_DIR = (
    PROJECT / "experiments" / "results"
    / "audio_quality"
)

def probe(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_streams", "-show_format",
        "-of", "json", str(path)
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True,
        timeout=60
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return json.loads(result.stdout)


def check_silence(path):
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner",
        "-i", str(path),
        "-af", "volumedetect",
        "-f", "null", "-"
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True,
        timeout=120
    )

    output = result.stderr

    if "mean_volume: -inf" in output:
        return "SILENT"

    if "mean_volume:" not in output:
        return "CHECK_FAILED"

    return "AUDIO_PRESENT"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_df = pd.read_csv(SOURCE_AUDIT)
    records = []

    for _, row in source_df.iterrows():
        video_id = str(row["video_id"])
        split = str(row["split"])

        wav = AUDIO_ROOT / split / f"{video_id}.wav"

        record = {
            "video_id": video_id,
            "split": split,
            "wav_path": str(wav),
            "readable": False,
            "sample_rate": None,
            "channels": None,
            "codec": None,
            "duration": None,
            "silence_status": None,
            "status": "FAILED",
            "error": None
        }

        try:
            if not wav.exists():
                raise FileNotFoundError("WAV missing")

            data = probe(wav)

            streams = [
                s for s in data.get("streams", [])
                if s.get("codec_type") == "audio"
            ]

            if not streams:
                raise RuntimeError("No audio stream")

            audio = streams[0]

            record["sample_rate"] = int(
                audio["sample_rate"]
            )
            record["channels"] = int(audio["channels"])
            record["codec"] = audio.get("codec_name")

            record["duration"] = float(
                data["format"]["duration"]
            )

            if (
                record["sample_rate"] != 16000
                or record["channels"] != 1
                or record["codec"] != "pcm_s16le"
            ):
                raise RuntimeError(
                    "Unexpected WAV format"
                )

            record["readable"] = True
            record["silence_status"] = check_silence(wav)

            if record["silence_status"] == "CHECK_FAILED":
                raise RuntimeError("Silence check failed")

            record["status"] = "SUCCESS"

        except Exception as e:
            record["error"] = str(e)

        records.append(record)

        if len(records) % 25 == 0:
            print(f"Checked {len(records)}/{len(source_df)}")

    df = pd.DataFrame(records)

    df.to_csv(
        OUTPUT_DIR / "audio_quality_report.csv",
        index=False
    )

    summary = {
        "total": len(df),
        "readable": int(df["readable"].sum()),
        "failed": int((df["status"] == "FAILED").sum()),
        "sample_rates": {
            str(k): int(v)
            for k, v in df["sample_rate"]
            .dropna().value_counts().items()
        },
        "channels": {
            str(k): int(v)
            for k, v in df["channels"]
            .dropna().value_counts().items()
        },
        "silence_status": {
            str(k): int(v)
            for k, v in df["silence_status"]
            .dropna().value_counts().items()
        }
    }

    with open(
        OUTPUT_DIR / "audio_quality_summary.json",
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n========== AUDIO QUALITY REPORT ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSaved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
