# LIVERA Frontend

Custom Streamlit research dashboard for the LIVERA recorded-video research prototype.

## Install (from project root)
```powershell
pip install streamlit plotly
```

## Run
```powershell
streamlit run frontend/app.py
```

The dashboard reads `experiments/results/fusion/livera_multimodal_report.csv` and `experiments/results/audio_event_classification/yamnet_audio_event_results.csv`. Run `python scripts/run_multimodal_fusion.py` first if the fusion report is missing.

Research integrity: text and vision models predict different modality annotation targets. YAMNet is audio-event screening. Fusion aligns independent outputs; it is not a trained unified hate classifier. This prototype analyses recorded videos, not live streams.
