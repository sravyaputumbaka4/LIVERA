
from pathlib import Path
import subprocess
import json
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

VIDEO_ROOT = PROJECT / "data" / "raw" / "videos"
OUTPUT_DIR = (
    PROJECT / "experiments" / "results"
    / "audio_verification"
)

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm"
}

SPLITS = ["train", "val", "test"]


def probe_video(path):
    command = [
        "ffprobe",
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=60
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())

    return json.loads(result.stdout)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEO_ROOT.exists():
        raise FileNotFoundError(VIDEO_ROOT)

    records = []

    for split in SPLITS:
        folder = VIDEO_ROOT / split

        if not folder.exists():
            print("Missing split folder:", folder)
            continue

        video_files = [
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in VIDEO_EXTENSIONS
        ]

        print(f"\nChecking {split}: {len(video_files)} videos")

        for index, path in enumerate(video_files, 1):
            record = {
                "video_id": path.stem,
                "filename": path.name,
                "split": split,
                "video_path": str(path.resolve()),
                "audio_present": False,
                "audio_codec": None,
                "sample_rate": None,
                "channels": None,
                "audio_duration": None,
                "video_duration": None,
                "status": "FAILED",
                "error": None
            }

            try:
                data = probe_video(path)

                audio_streams = [
                    s for s in data.get("streams", [])
                    if s.get("codec_type") == "audio"
                ]

                video_streams = [
                    s for s in data.get("streams", [])
                    if s.get("codec_type") == "video"
                ]

                if not audio_streams:
                    record["status"] = "NO_AUDIO"
                else:
                    audio = audio_streams[0]

                    record["audio_present"] = True
                    record["audio_codec"] = audio.get("codec_name")
                    record["sample_rate"] = audio.get("sample_rate")
                    record["channels"] = audio.get("channels")
                    record["audio_duration"] = audio.get(
                        "duration"
                    )

                    record["status"] = "AUDIO_FOUND"

                if video_streams:
                    record["video_duration"] = (
                        video_streams[0].get("duration")
                        or data.get("format", {}).get("duration")
                    )

            except Exception as e:
                record["error"] = str(e)

            records.append(record)

            if index % 25 == 0:
                print(f"Processed {index}/{len(video_files)}")

    df = pd.DataFrame(records)

    if df.empty:
        print("No videos found.")
        return

    df.to_csv(
        OUTPUT_DIR / "audio_source_audit.csv",
        index=False
    )

    summary = {
        "total_videos": int(len(df)),
        "audio_found": int(df["audio_present"].sum()),
        "no_audio": int((df["status"] == "NO_AUDIO").sum()),
        "probe_failures": int((df["status"] == "FAILED").sum()),
        "sample_rates": {
            str(k): int(v)
            for k, v in df["sample_rate"]
            .dropna().value_counts().items()
        },
        "channel_counts": {
            str(k): int(v)
            for k, v in df["channels"]
            .dropna().value_counts().items()
        },
        "audio_codecs": {
            str(k): int(v)
            for k, v in df["audio_codec"]
            .dropna().value_counts().items()
        },
        "split_counts": {
            str(k): int(v)
            for k, v in df["split"].value_counts().items()
        }
    }

    with open(
        OUTPUT_DIR / "audio_source_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n========== AUDIO SOURCE AUDIT ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nReports saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
