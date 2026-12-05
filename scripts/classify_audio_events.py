"""
LIVERA: pretrained YAMNet audio-event screening (CPU).
From project root:
  pip install tensorflow tensorflow-hub soundfile numpy
  python scripts/classify_audio_events.py

First run downloads YAMNet and its class map. Results are screening suggestions,
not ground-truth labels; review mixed and uncertain clips.
"""
from pathlib import Path
import csv, json, urllib.request
import numpy as np
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub

PROJECT = Path(__file__).resolve().parents[1]
AUDIO_ROOT = PROJECT / "data" / "processed" / "audio"
OUT_DIR = PROJECT / "experiments" / "results" / "audio_event_classification"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASS_MAP = OUT_DIR / "yamnet_class_map.csv"
CLASS_MAP_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
MODEL_URL = "https://tfhub.dev/google/yamnet/1"
SR = 16000

SPEECH = {
    "Speech", "Male speech, man speaking", "Female speech, woman speaking",
    "Child speech, kid speaking", "Conversation", "Narration, monologue",
    "Babbling", "Speech synthesizer",
}
MUSIC = {
    "Music", "Musical instrument", "Music genre", "Pop music", "Hip hop music",
    "Rock music", "Classical music", "Singing", "Choir", "A capella",
    "Background music", "Song", "Electronic music", "Dance music",
}

def read_labels():
    if not CLASS_MAP.exists():
        print("Downloading YAMNet class map...")
        urllib.request.urlretrieve(CLASS_MAP_URL, CLASS_MAP)
    with CLASS_MAP.open(encoding="utf-8") as f:
        labels = [r["display_name"] for r in csv.DictReader(f)]
    if len(labels) != 521:
        raise RuntimeError(f"YAMNet class map should contain 521 labels, got {len(labels)}")
    return labels

def load_wave(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        new_len = int(round(len(x) * SR / sr))
        x = tf.signal.resample(tf.convert_to_tensor(x), new_len).numpy()
    return np.asarray(x, dtype=np.float32)

def main():
    files = []
    for split in ("train", "val", "test"):
        d = AUDIO_ROOT / split
        if d.exists():
            files.extend(sorted(d.glob("*.wav")))
    if not files:
        raise FileNotFoundError(f"No WAV files found in {AUDIO_ROOT}")

    labels = read_labels()
    print(f"Found {len(files)} WAV files. Loading YAMNet...")
    model = hub.load(MODEL_URL)
    infer = model.signatures["serving_default"]
    speech_idx = [i for i, name in enumerate(labels) if name in SPEECH]
    music_idx = [i for i, name in enumerate(labels) if name in MUSIC]
    rows = []

    for n, path in enumerate(files, 1):
        row = {
            "video_id": path.stem, "split": path.parent.name,
            "audio_path": str(path.relative_to(PROJECT)),
            "speech_score": 0.0, "music_score": 0.0,
            "top_audio_events": "", "audio_event_status": "UNKNOWN", "error": "",
        }
        try:
            audio = load_wave(path)
            if len(audio) < SR // 2:
                row["audio_event_status"] = "TOO_SHORT_REVIEW"
            else:
                out = infer(waveform=tf.convert_to_tensor(audio))
                mean_scores = np.mean(out["output_0"].numpy(), axis=0)
                sp = float(np.sum(mean_scores[speech_idx]))
                mu = float(np.sum(mean_scores[music_idx]))
                row["speech_score"], row["music_score"] = round(sp, 6), round(mu, 6)
                top = np.argsort(mean_scores)[::-1][:8]
                row["top_audio_events"] = " | ".join(
                    f"{labels[j]}:{mean_scores[j]:.3f}" for j in top
                )
                if sp >= 0.20 and mu >= 0.20:
                    status = "MIXED_SPEECH_AND_MUSIC_REVIEW"
                elif sp >= 0.20 and sp >= mu:
                    status = "SPEECH_LIKELY_REVIEW"
                elif mu >= 0.20 and mu > sp:
                    status = "MUSIC_LIKELY_REVIEW"
                else:
                    status = "UNCERTAIN_REVIEW"
                row["audio_event_status"] = status
        except Exception as e:
            row["audio_event_status"] = "PROCESSING_ERROR"
            row["error"] = repr(e)

        rows.append(row)
        with (OUT_DIR / "yamnet_audio_event_results.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[{n}/{len(files)}] {path.stem}: {row['audio_event_status']} "
              f"| speech={row['speech_score']:.3f} | music={row['music_score']:.3f}")

    counts = {}
    for r in rows:
        counts[r["audio_event_status"]] = counts.get(r["audio_event_status"], 0) + 1
    summary = {
        "total_audio_files": len(rows),
        "model": "Google YAMNet pretrained on AudioSet",
        "sample_rate_hz": SR,
        "screening_threshold": 0.20,
        "status_counts": counts,
        "caution": "Aggregated class scores are not calibrated probabilities. "
                   "YAMNet can confuse music, singing and speech. Review results."
    }
    with (OUT_DIR / "yamnet_audio_event_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nCOMPLETE\n" + json.dumps(summary, indent=2))
    print(f"CSV: {OUT_DIR / 'yamnet_audio_event_results.csv'}")
    print(f"JSON: {OUT_DIR / 'yamnet_audio_event_summary.json'}")

if __name__ == "__main__":
    main()
