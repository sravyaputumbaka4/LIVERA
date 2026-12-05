from pathlib import Path
import csv, hashlib, json, subprocess
from common import PROJECT_ROOT, VIDEO_DIR, MANIFEST_DIR, RESULT_DIR, find_videos, write_json


def probe(path: Path):
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(p.stdout or "{}")
        streams = data.get("streams", [])
        duration = float(data.get("format", {}).get("duration", 0) or 0)
        return True, duration, any(s.get("codec_type") == "audio" for s in streams), ""
    except Exception as e:
        return False, None, False, str(e)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = find_videos()
    print("Project:", PROJECT_ROOT)
    print("Video input folder:", VIDEO_DIR)
    print("Videos discovered:", len(files))
    rows, readable, failures, audio_count = [], 0, 0, 0
    for i, path in enumerate(files, 1):
        ok, duration, has_audio, error = probe(path)
        readable += int(ok)
        failures += int(not ok)
        audio_count += int(has_audio)
        rows.append({"relative_path": str(path.relative_to(PROJECT_ROOT)), "filename": path.name,
                     "size_bytes": path.stat().st_size, "readable": ok, "duration_seconds": duration,
                     "has_audio": has_audio, "sha256": sha256(path), "error": error})
        if i % 50 == 0 or i == len(files):
            print(f"Checked {i}/{len(files)}")
    csv_path = MANIFEST_DIR / "video_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["relative_path", "filename", "size_bytes", "readable", "duration_seconds", "has_audio", "sha256", "error"])
        writer.writeheader(); writer.writerows(rows)
    summary = {"video_folder": str(VIDEO_DIR), "total_videos": len(files), "readable_videos": readable,
               "unreadable_videos": failures, "videos_with_audio": audio_count,
               "videos_without_audio": len(files)-audio_count, "inventory_csv": str(csv_path)}
    write_json(RESULT_DIR / "dehate_video_audit.json", summary)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()
