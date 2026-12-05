
from pathlib import Path
from collections import Counter
import pandas as pd
import json

# Project paths
PROJECT = Path(__file__).resolve().parents[1]

EXCEL_FILE = PROJECT / "data" / "raw" / "annotations" / "DeHate.xlsx"
VIDEO_ROOT = PROJECT / "data" / "raw" / "videos"
OUTPUT_DIR = PROJECT / "experiments" / "results" / "dataset_verification"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SPLITS = ["train", "val", "test"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not EXCEL_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {EXCEL_FILE}"
        )

    if not VIDEO_ROOT.exists():
        raise FileNotFoundError(
            f"Video directory not found: {VIDEO_ROOT}"
        )

    # Read official annotations
    df = pd.read_excel(
        EXCEL_FILE,
        sheet_name="Sheet1",
        dtype={"Video ID": "string"}
    )

    required = ["Video ID", "Hate", "Split"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing Excel columns: {missing}")

    df["Video ID"] = df["Video ID"].str.strip()
    df["Split"] = df["Split"].astype(str).str.strip().str.lower()

    # Check annotation IDs
    duplicate_annotations = df[
        df["Video ID"].duplicated(keep=False)
    ].sort_values("Video ID")

    annotation_ids = set(df["Video ID"].dropna())

    # Index video files
    video_records = []

    for split in SPLITS:
        folder = VIDEO_ROOT / split

        if not folder.exists():
            print(f"WARNING: Missing folder: {folder}")
            continue

        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                video_records.append({
                    "video_id": path.stem.strip(),
                    "filename": path.name,
                    "video_path": str(path.resolve()),
                    "folder_split": split
                })

    videos = pd.DataFrame(video_records)

    if videos.empty:
        print("No video files found. Check your video folders.")
        return

    # Identify duplicate local video IDs
    duplicate_videos = videos[
        videos["video_id"].duplicated(keep=False)
    ].sort_values("video_id")

    # Match IDs
    matched = videos.merge(
        df,
        left_on="video_id",
        right_on="Video ID",
        how="left",
        indicator=True,
        validate="many_to_many"
    )

    matched["annotation_found"] = matched["_merge"].eq("both")
    matched["split_matches"] = (
        matched["folder_split"] == matched["Split"]
    )

    valid_matches = matched[
        matched["annotation_found"] &
        matched["split_matches"]
    ].copy()

    unmatched_videos = matched[
        ~matched["annotation_found"]
    ].copy()

    split_mismatches = matched[
        matched["annotation_found"] &
        ~matched["split_matches"]
    ].copy()

    # Official annotations without local videos
    local_ids = set(videos["video_id"])
    missing_local = df[
        ~df["Video ID"].isin(local_ids)
    ].copy()

    # Save reports
    valid_matches.to_csv(
        OUTPUT_DIR / "matched_manifest.csv",
        index=False
    )

    unmatched_videos.to_csv(
        OUTPUT_DIR / "unmatched_videos.csv",
        index=False
    )

    missing_local.to_csv(
        OUTPUT_DIR / "annotations_without_local_videos.csv",
        index=False
    )

    duplicate_annotations.to_csv(
        OUTPUT_DIR / "duplicate_annotation_ids.csv",
        index=False
    )

    duplicate_videos.to_csv(
        OUTPUT_DIR / "duplicate_local_video_ids.csv",
        index=False
    )

    split_mismatches.to_csv(
        OUTPUT_DIR / "split_mismatches.csv",
        index=False
    )

    # Summary
    summary = {
        "annotation_records": int(len(df)),
        "unique_annotation_ids": int(df["Video ID"].nunique()),
        "local_video_files": int(len(videos)),
        "unique_local_video_ids": int(videos["video_id"].nunique()),
        "matched_records": int(matched["annotation_found"].sum()),
        "unmatched_video_files": int(len(unmatched_videos)),
        "annotations_without_local_video": int(len(missing_local)),
        "duplicate_annotation_rows": int(len(duplicate_annotations)),
        "duplicate_local_video_rows": int(len(duplicate_videos)),
        "split_mismatches": int(len(split_mismatches)),
        "valid_matches_with_correct_split": int(len(valid_matches)),
        "official_split_counts": {
            str(k): int(v)
            for k, v in df["Split"].value_counts().items()
        },
        "local_video_split_counts": {
            str(k): int(v)
            for k, v in videos["folder_split"].value_counts().items()
        }
    }

    with open(
        OUTPUT_DIR / "mapping_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n========== DEHATE MAPPING REPORT ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
