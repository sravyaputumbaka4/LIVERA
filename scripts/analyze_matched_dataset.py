
from pathlib import Path
import pandas as pd
import ast
import json

PROJECT = Path(__file__).resolve().parents[1]

MANIFEST = (
    PROJECT / "experiments" / "results"
    / "dataset_verification" / "matched_manifest.csv"
)

OUTPUT = (
    PROJECT / "experiments" / "results"
    / "dataset_analysis"
)

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST}"
        )

    df = pd.read_csv(MANIFEST)

    print("\n========== LIVERA DATASET ANALYSIS ==========")

    print("\n1. Dataset overview")
    print("Total videos:", len(df))
    print("Unique IDs:", df["Video ID"].nunique())

    print("\n2. Hate classification")
    print(df["Explicit or Implicit"].value_counts())

    print("\n3. Official dataset splits")
    print(pd.crosstab(
        df["Split"],
        df["Explicit or Implicit"],
        margins=True
    ))

    print("\n4. Modality annotation distribution")
    modalities = [
        "Textual Content",
        "Audio Content",
        "Visual Content"
    ]

    for col in modalities:
        print(f"\n{col}")
        print(df[col].value_counts(dropna=False))

    print("\n5. Modality annotations by hate class")
    for col in modalities:
        print(f"\n{col}")
        print(pd.crosstab(
            df["Explicit or Implicit"],
            df[col]
        ))

    print("\n6. Target group distribution")
    targets = [
        "Race", "Gender", "Religion",
        "Sexual Orientation", "Disability",
        "Immigration"
    ]

    for col in targets:
        print(f"{col}: {df[col].value_counts().to_dict()}")

    print("\n7. Segment annotation inspection")

    def inspect_segment(value):
        try:
            parsed = ast.literal_eval(str(value))
            if not isinstance(parsed, list):
                return "invalid_format"

            if len(parsed) == 0:
                return "empty"

            if parsed == [(0, 0)] or parsed == [[0, 0]]:
                return "zero_placeholder_candidate"

            valid = all(
                isinstance(x, (list, tuple))
                and len(x) == 2
                and isinstance(x[0], (int, float))
                and isinstance(x[1], (int, float))
                for x in parsed
            )

            if not valid:
                return "invalid_format"

            if any(start >= end for start, end in parsed):
                return "needs_review"

            return "nonzero_intervals"

        except Exception:
            return "invalid_format"

    df["segment_status"] = df["Hate Segment"].apply(
        inspect_segment
    )

    print(df["segment_status"].value_counts())

    print("\n8. Save analysis files")

    df.to_csv(
        OUTPUT / "analyzed_manifest.csv",
        index=False
    )

    summary = {
        "total_videos": int(len(df)),
        "unique_video_ids": int(df["Video ID"].nunique()),
        "class_distribution": {
            str(k): int(v)
            for k, v in df["Explicit or Implicit"]
            .value_counts().items()
        },
        "split_distribution": {
            str(k): int(v)
            for k, v in df["Split"].value_counts().items()
        },
        "segment_status": {
            str(k): int(v)
            for k, v in df["segment_status"]
            .value_counts().items()
        }
    }

    with open(
        OUTPUT / "analysis_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\nAnalysis saved to:", OUTPUT)
    print("\n========== ANALYSIS COMPLETE ==========")


if __name__ == "__main__":
    main()
