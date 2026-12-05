
import subprocess
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

MANIFEST = PROJECT / "experiments/results/dataset_analysis/analyzed_manifest.csv"
OUTPUT_DIR = PROJECT / "data/processed/vision"

df = pd.read_csv(MANIFEST)

def get_duration(video_path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path)
        ],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    return float(result.stdout.strip())


def extract_frame(video_path, output_path, timestamp):
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", str(timestamp),
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf",
            "scale=224:224:force_original_aspect_ratio=decrease,"
            "pad=224:224:(ow-iw)/2:(oh-ih)/2",
            "-q:v", "2",
            str(output_path)
        ],
        capture_output=True,
        text=True
    )

    return result.returncode == 0 and output_path.exists()


results = []

print("Starting representative frame extraction...")
print("Total videos:", len(df))

for index, row in df.iterrows():

    video_id = str(row["video_id"])
    split = str(row["folder_split"])
    video_path = Path(row["video_path"])

    output_folder = OUTPUT_DIR / split
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / f"{video_id}.jpg"

    status = "FAILED"
    duration = None

    try:
        if not video_path.exists():
            raise FileNotFoundError(str(video_path))

        duration = get_duration(video_path)

        if duration <= 0:
            raise ValueError("Invalid video duration")

        timestamp = duration / 2

        if extract_frame(video_path, output_path, timestamp):
            status = "SUCCESS"

    except Exception as error:
        print(f"Error: {video_id}: {error}")

    results.append({
        "video_id": video_id,
        "split": split,
        "video_path": str(video_path),
        "frame_path": str(output_path) if status == "SUCCESS" else "",
        "duration_seconds": duration,
        "status": status
    })

    if (index + 1) % 25 == 0:
        print(f"Processed {index + 1}/{len(df)}")

report = pd.DataFrame(results)

report_dir = PROJECT / "experiments/results/vision"
report_dir.mkdir(parents=True, exist_ok=True)

report.to_csv(
    report_dir / "frame_extraction_report.csv",
    index=False
)

print("\nFRAME EXTRACTION COMPLETE")
print(report["status"].value_counts())
print("\nSplit distribution:")
print(pd.crosstab(report["split"], report["status"]))

print("\nReport saved:")
print("experiments/results/vision/frame_extraction_report.csv")
