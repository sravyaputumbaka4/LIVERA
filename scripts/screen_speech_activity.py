"""
LIVERA CPU-friendly speech-activity screening (FFmpeg decoding).

Run from the LIVERA project root:
    python scripts/screen_speech_activity.py

Requires:
    pip install faster-whisper numpy
    FFmpeg installed and available on PATH.

This uses FFmpeg to decode WAVs to float32 audio before passing samples to
Faster-Whisper. This avoids PyAV's file-opening path, which can fail in some
Windows environments.

IMPORTANT:
VAD is only a speech-activity screen, not a definitive speech/music classifier.
Music can trigger false positives. Review uncertain cases before assigning
final modality labels.
"""
from pathlib import Path
import csv
import json
import shutil
import subprocess
import wave

import numpy as np
from faster_whisper import WhisperModel

PROJECT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = PROJECT / "data" / "processed" / "audio"
OUT_DIR = PROJECT / "experiments" / "results" / "speech_screening"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
VAD_PARAMETERS = {
    "threshold": 0.55,
    "min_speech_duration_ms": 500,
    "min_silence_duration_ms": 500,
    "speech_pad_ms": 200,
}

def get_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())

def decode_with_ffmpeg(path: Path) -> np.ndarray:
    command = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", str(path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "pipe:1",
    ]
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace")[-1200:]
        raise RuntimeError(f"FFmpeg decode failed: {message}")
    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError("FFmpeg returned an empty audio signal.")
    return audio

def save_progress(rows):
    csv_path = OUT_DIR / "speech_activity_screening.csv"
    if not rows:
        return
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def main():
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError(
            "FFmpeg was not found on PATH. Open a new PowerShell window "
            "and confirm: ffmpeg -version"
        )

    files = []
    for split in ("train", "val", "test"):
        folder = AUDIO_ROOT / split
        if folder.exists():
            files.extend(sorted(folder.glob("*.wav")))
    if not files:
        raise FileNotFoundError(f"No WAV files found under {AUDIO_ROOT}")

    print(f"Found {len(files)} WAV files.")
    print("Loading Faster-Whisper tiny on CPU (int8)...")
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    rows = []

    for i, path in enumerate(files, 1):
        duration = get_duration(path)
        row = {
            "video_id": path.stem,
            "split": path.parent.name,
            "audio_path": str(path.relative_to(PROJECT)),
            "duration_seconds": round(duration, 3),
            "vad_regions": 0,
            "vad_speech_seconds": 0.0,
            "speech_activity_ratio": 0.0,
            "screening_status": "UNKNOWN",
            "transcript_preview": "",
            "error": "",
        }

        try:
            audio = decode_with_ffmpeg(path)
            segments, info = model.transcribe(
                audio,
                beam_size=1,
                vad_filter=True,
                vad_parameters=VAD_PARAMETERS,
                condition_on_previous_text=False,
            )
            segments = list(segments)
            speech_seconds = sum(
                max(0.0, float(s.end) - float(s.start)) for s in segments
            )
            speech_seconds = min(speech_seconds, duration)
            ratio = speech_seconds / duration if duration else 0.0

            row["vad_regions"] = len(segments)
            row["vad_speech_seconds"] = round(speech_seconds, 3)
            row["speech_activity_ratio"] = round(ratio, 4)
            row["transcript_preview"] = " ".join(
                (s.text or "").strip() for s in segments
            )[:500]
            row["screening_status"] = (
                "NO_SPEECH_ACTIVITY_DETECTED"
                if not segments or speech_seconds < 0.5
                else "POSSIBLE_SPEECH_REVIEW"
            )
        except Exception as exc:
            row["screening_status"] = "PROCESSING_ERROR"
            row["error"] = repr(exc)

        rows.append(row)
        save_progress(rows)
        print(
            f"[{i}/{len(files)}] {path.stem}: {row['screening_status']} "
            f"| VAD regions={row['vad_regions']} "
            f"| speech seconds={row['vad_speech_seconds']}"
        )

    counts = {}
    for row in rows:
        counts[row["screening_status"]] = (
            counts.get(row["screening_status"], 0) + 1
        )

    summary = {
        "total_audio_files": len(rows),
        "model": "faster-whisper-tiny",
        "device": "cpu",
        "compute_type": "int8",
        "decoder": "FFmpeg to float32 mono 16kHz",
        "vad_parameters": VAD_PARAMETERS,
        "screening_status_counts": counts,
        "note": (
            "VAD is a speech-activity screen, not verified speech/music "
            "classification. Music can cause false positives."
        ),
    }
    with (OUT_DIR / "speech_activity_screening_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nSCREENING COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"CSV: {OUT_DIR / 'speech_activity_screening.csv'}")
    print(f"JSON: {OUT_DIR / 'speech_activity_screening_summary.json'}")

if __name__ == "__main__":
    main()
