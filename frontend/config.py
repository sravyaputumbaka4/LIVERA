from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "experiments" / "results"
FUSION_CSV = RESULTS / "fusion" / "livera_multimodal_report.csv"
FUSION_SUMMARY = RESULTS / "fusion" / "fusion_summary.json"
