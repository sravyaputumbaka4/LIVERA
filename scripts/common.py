from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = PROJECT_ROOT / "data" / "raw" / "videos"
AUDIO_DIR = PROJECT_ROOT / "data" / "processed" / "audio"
FRAME_DIR = PROJECT_ROOT / "data" / "processed" / "frames"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"
RESULT_DIR = PROJECT_ROOT / "experiments" / "results"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

for folder in (AUDIO_DIR, FRAME_DIR, MANIFEST_DIR, RESULT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

def find_videos():
    if not VIDEO_DIR.exists():
        return []
    return sorted(p for p in VIDEO_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)

def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
