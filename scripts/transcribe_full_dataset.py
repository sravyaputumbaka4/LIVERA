import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

PROJECT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = PROJECT / "data" / "processed" / "audio"
OUT_DIR = PROJECT / "experiments" / "results" / "transcripts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

JSONL_PATH = OUT_DIR / "full_transcripts.jsonl"
JSON_PATH = OUT_DIR / "full_transcripts.json"
CSV_PATH = OUT_DIR / "full_transcripts_summary.csv"
SUMMARY_PATH = OUT_DIR / "full_transcription_summary.json"

MODEL_SIZE = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
BEAM_SIZE = 1
VAD_FILTER = True

def decode_audio(path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", "16000", "-"
    ]
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"FFmpeg decode failed: {message}")
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError("Decoded audio is empty")
    return audio

def load_completed():
    completed = {}
    if JSONL_PATH.exists():
        with JSONL_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if item.get("status") in {"SUCCESS", "EMPTY_TRANSCRIPT"}:
                        completed[item["video_id"]] = item
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed

def main():
    audio_files = []
    for split in ("train", "val", "test"):
        folder = AUDIO_ROOT / split
        if folder.exists():
            audio_files.extend(sorted(folder.glob("*.wav")))

    print(f"Project: {PROJECT}")
    print(f"Audio files found: {len(audio_files)}")
    if not audio_files:
        print(f"No WAV files found under: {AUDIO_ROOT}")
        sys.exit(1)

    print(f"Loading Faster-Whisper {MODEL_SIZE} on {DEVICE} ({COMPUTE_TYPE})...")
    model = WhisperModel(
        MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE
    )

    completed = load_completed()
    print(f"Already completed (will skip): {len(completed)}")

    started = time.time()
    processed_this_run = 0
    failed_this_run = 0

    with JSONL_PATH.open("a", encoding="utf-8") as out:
        for index, audio_path in enumerate(audio_files, 1):
            video_id = audio_path.stem
            if video_id in completed:
                continue

            split = audio_path.parent.name
            print(f"\n[{index}/{len(audio_files)}] {video_id} ({split})")
            record = {
                "video_id": video_id,
                "split": split,
                "audio_path": str(audio_path.relative_to(PROJECT)),
                "status": "PROCESSING_ERROR",
                "language": None,
                "language_probability": None,
                "text": "",
                "segments": [],
                "error": None
            }

            try:
                audio = decode_audio(audio_path)
                segments, info = model.transcribe(
                    audio,
                    beam_size=BEAM_SIZE,
                    vad_filter=VAD_FILTER,
                    condition_on_previous_text=False
                )

                segment_list = []
                text_parts = []
                for seg in segments:
                    seg_text = (seg.text or "").strip()
                    if seg_text:
                        text_parts.append(seg_text)
                    segment_list.append({
                        "start": round(float(seg.start), 3),
                        "end": round(float(seg.end), 3),
                        "text": seg_text
                    })

                transcript = " ".join(text_parts).strip()
                record.update({
                    "status": "SUCCESS" if transcript else "EMPTY_TRANSCRIPT",
                    "language": getattr(info, "language", None),
                    "language_probability": round(
                        float(getattr(info, "language_probability", 0.0)), 6
                    ),
                    "text": transcript,
                    "segments": segment_list
                })
                processed_this_run += 1
                print(
                    f"Status: {record['status']} | "
                    f"Language: {record['language']} | "
                    f"Segments: {len(segment_list)} | "
                    f"Characters: {len(transcript)}"
                )

            except Exception as exc:
                record["error"] = repr(exc)
                failed_this_run += 1
                print("ERROR:", repr(exc))

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()

    # Re-read the append-only file and retain the latest result for each ID.
    latest = {}
    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                latest[item["video_id"]] = item
            except (json.JSONDecodeError, KeyError):
                continue

    ordered = [latest[p.stem] for p in audio_files if p.stem in latest]
    with JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)

    summary_fields = [
        "video_id", "split", "status", "language",
        "language_probability", "segment_count", "character_count", "error"
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for item in ordered:
            writer.writerow({
                "video_id": item.get("video_id"),
                "split": item.get("split"),
                "status": item.get("status"),
                "language": item.get("language"),
                "language_probability": item.get("language_probability"),
                "segment_count": len(item.get("segments", [])),
                "character_count": len(item.get("text", "")),
                "error": item.get("error")
            })

    counts = {}
    for item in ordered:
        counts[item.get("status", "UNKNOWN")] = (
            counts.get(item.get("status", "UNKNOWN"), 0) + 1
        )

    summary = {
        "model": "Faster-Whisper base",
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "beam_size": BEAM_SIZE,
        "vad_filter": VAD_FILTER,
        "audio_files_found": len(audio_files),
        "records_written": len(ordered),
        "status_counts": counts,
        "processed_this_run": processed_this_run,
        "failed_this_run": failed_this_run,
        "elapsed_minutes_this_run": round((time.time() - started) / 60, 2),
        "outputs": {
            "jsonl": str(JSONL_PATH.relative_to(PROJECT)),
            "json": str(JSON_PATH.relative_to(PROJECT)),
            "csv": str(CSV_PATH.relative_to(PROJECT))
        }
    }
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== TRANSCRIPTION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nIf interrupted, rerun this script; completed successful/empty clips are skipped.")

if __name__ == "__main__":
    main()
