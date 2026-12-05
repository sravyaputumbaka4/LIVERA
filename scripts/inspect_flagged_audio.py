
import wave
import numpy as np
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

VIDEO_IDS = [
    "-uwwrPHYOTc",
    "0eZbbJc0tyhI",
    "0TkO7wkbaiRy"
]

AUDIO_DIRS = [
    PROJECT / "data/processed/audio/train",
    PROJECT / "data/processed/audio/val",
    PROJECT / "data/processed/audio/test"
]

OUTPUT_DIR = PROJECT / "experiments/results/audio_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_audio(video_id):
    for folder in AUDIO_DIRS:
        path = folder / f"{video_id}.wav"
        if path.exists():
            return path
    return None


def inspect_audio(path):
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        frames = wav.getnframes()
        sample_width = wav.getsampwidth()

        raw = wav.readframes(frames)

    if sample_width != 2:
        raise ValueError(
            f"Expected 16-bit PCM, got {sample_width * 8}-bit"
        )

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if len(audio) == 0:
        raise ValueError("Audio contains no samples")

    audio /= 32768.0

    duration = len(audio) / sample_rate
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # Percentage of samples with amplitude below 0.001
    quiet_percentage = float(
        np.mean(np.abs(audio) < 0.001) * 100
    )

    return {
        "sample_rate": sample_rate,
        "duration_seconds": round(duration, 2),
        "channels": channels,
        "peak_amplitude": round(peak, 6),
        "rms_amplitude": round(rms, 6),
        "quiet_samples_percentage": round(quiet_percentage, 2)
    }


print("\n========== FLAGGED AUDIO INSPECTION ==========")

for video_id in VIDEO_IDS:
    print(f"\nVideo ID: {video_id}")

    audio_path = find_audio(video_id)

    if audio_path is None:
        print("AUDIO FILE NOT FOUND")
        continue

    try:
        stats = inspect_audio(audio_path)

        for key, value in stats.items():
            print(f"{key}: {value}")

    except Exception as e:
        print("Inspection error:", e)
