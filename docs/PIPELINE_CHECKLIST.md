# Data verification checklist

| Stage | Script | Expected artifact |
|---|---|---|
| Environment | `scripts/verify_environment.py` | dependency and folder status in terminal |
| Dataset inventory/readability | `scripts/inspect_dehate.py` | `data/manifests/video_inventory.csv`, `experiments/results/dehate_video_audit.json` |
| Duration distribution | `scripts/check_video_stats.py` | `experiments/results/video_duration_statistics.json` |
| Frame sampling | `scripts/prepare_media.py` | `data/processed/frames/<video_stem>/*.jpg`, `media_preparation_summary.json` |
| Audio extraction | `scripts/extract_audio.py` | `data/processed/audio/*.wav`, `audio_extraction_summary.json` |
| ASR smoke test | `scripts/transcribe_sample.py` | `sample_transcripts_<model>.json` |

Run stages in order. Check each summary before moving to the next. Record the script date, software versions, counts, and any errors in the project log. These checks establish media integrity and preparation only; they do not establish content labels or classifier performance.
