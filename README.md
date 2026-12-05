# LIVERA — Phase 2 recorded-video prototype

This package is a clean, reproducible starting point for the **recorded-video** phase of LIVERA. It contains dataset verification, video statistics, frame extraction, audio extraction, and optional sample transcription scripts. It does **not** include your private DeHate videos, pretrained model weights, or ground-truth labels.

## 1. Project layout

- `data/raw/videos/` — place the original MP4 files here (do not rename or delete your source copy).
- `data/processed/frames/` — three sampled frames per readable video.
- `data/processed/audio/` — extracted mono 16 kHz WAV files.
- `data/manifests/` — CSV inventories and checksums.
- `experiments/results/` — JSON summaries and transcript outputs.
- `scripts/` — all verification and preparation scripts.

All paths are resolved relative to each script's location. **Run commands from the `LIVERA` project root** as shown below; the scripts will still locate their project folders if launched from another working directory.

## 2. Environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install FFmpeg and ensure both `ffmpeg` and `ffprobe` are available on PATH. Check:

```powershell
ffmpeg -version
ffprobe -version
```

## 3. Add the dataset

Copy your 455 original MP4 files into `data/raw/videos/`. Keep an untouched backup elsewhere. The scripts accept `.mp4`, `.mov`, `.mkv`, and `.avi` files.

## 4. Run the verification and preparation sequence

From the `LIVERA` folder:

```powershell
python scripts/inspect_dehate.py
python scripts/check_video_stats.py
python scripts/prepare_media.py
python scripts/extract_audio.py
```

Outputs are written to `data/manifests/` and `experiments/results/`. Each script prints the exact input/output paths and counts. Re-running preparation overwrites files with the same stem; do not run two copies simultaneously.

## 5. Optional Whisper transcription smoke test

Install the optional transcription dependency:

```powershell
pip install faster-whisper av
```

Then transcribe a small sample (default 10 files):

```powershell
python scripts/transcribe_sample.py --limit 10 --model base
```

This script decodes audio through FFmpeg and passes a NumPy waveform to Faster-Whisper, avoiding the PyAV `metadata_errors` file-opening path. Model download requires internet access the first time. CPU inference can be slow. Use `--limit 2` for a quick smoke test.

## 6. Important research safeguards

- A folder of videos without labels is **unlabelled data**. The scripts verify files and prepare media; they do not create hate/non-hate ground truth.
- Whisper is speech-to-text (ASR), not a hate-speech detector. Any transcript risk score must come from a separately specified classifier.
- Extracted frames or CLIP embeddings alone are not a validated visual hate classifier.
- Do not report accuracy, precision, recall, F1, or claim model performance without suitable ground-truth labels and a documented evaluation split.
- This package processes recorded videos. It does not implement live-stream ingestion or claim real-time moderation.

## 7. Troubleshooting

- If `0 videos found`, check that MP4s are directly inside `data/raw/videos/` (subfolders are searched too).
- If `ffmpeg not found`, install FFmpeg and reopen PowerShell/VS Code so PATH refreshes.
- If a video has no audio stream, it is recorded in the extraction summary and skipped; it is not a script crash.
- If Whisper reports 0 files, check that `data/processed/audio/` contains `.wav` files. The script prints the resolved folder before processing.
