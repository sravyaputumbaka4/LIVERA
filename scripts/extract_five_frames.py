
import subprocess
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

MANIFEST = PROJECT / "experiments/results/dataset_analysis/analyzed_manifest.csv"
OUTPUT_DIR = PROJECT / "data/processed/vision/frames5"
REPORT_DIR = PROJECT / "experiments/results/vision"

POSITIONS = [0.10, 0.30, 0.50, 0.70, 0.90]

df = pd.read_csv(MANIFEST)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

    return result.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0


records = []

print("FIVE-FRAME EXTRACTION STARTED")
print("Videos:", len(df))

for index, row in df.iterrows():

    video_id = str(row["video_id"])
    split = str(row["folder_split"])
    video_path = Path(row["video_path"])

    video_output = OUTPUT_DIR / split / video_id
    video_output.mkdir(parents=True, exist_ok=True)

    success_count = 0
    duration = None
    errors = []

    try:
        if not video_path.exists():
            raise FileNotFoundError(video_path)

        duration = get_duration(video_path)

        if duration <= 0:
            raise ValueError("Invalid video duration")

        for position in POSITIONS:
            timestamp = duration * position
            frame_path = video_output / f"frame_{int(position * 100):02d}.jpg"

            success = extract_frame(
                video_path,
                frame_path,
                timestamp
            )

            if success:
                success_count += 1
            else:
                errors.append(f"Extraction failed at {position:.0%}")

    except Exception as error:
        errors.append(str(error))

    records.append({
        "video_id": video_id,
        "split": split,
        "video_path": str(video_path),
        "duration_seconds": duration,
        "expected_frames": len(POSITIONS),
        "successful_frames": success_count,
        "status": "SUCCESS" if success_count == 5 else "PARTIAL_OR_FAILED",
        "errors": "; ".join(errors)
    })

    if (index + 1) % 25 == 0:
        print(f"Processed {index + 1}/{len(df)}")

report = pd.DataFrame(records)

report.to_csv(
    REPORT_DIR / "five_frame_extraction_report.csv",
    index=False
)

print("\nEXTRACTION COMPLETE")
print("Total videos:", len(report))
print("Complete videos:", int((report["successful_frames"] == 5).sum()))
print("Total extracted frames:", int(report["successful_frames"].sum()))

print("\nSplit summary:")
print(
    report.groupby("split")["successful_frames"]
    .agg(["count", "sum"])
)

print("\nReport:")
print("experiments/results/vision/five_frame_extraction_report.csv")
