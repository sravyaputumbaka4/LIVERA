from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "experiments" / "results"
FUSION = RESULTS / "fusion" / "livera_multimodal_report.csv"
YAMNET = RESULTS / "audio_event_classification" / "yamnet_audio_event_results.csv"

st.set_page_config(page_title="LIVERA | Research Console", page_icon="◈", layout="wide")
css = HERE / "assets" / "style.css"
if css.exists():
    st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

def heading(kicker, title, subtitle=""):
    st.markdown(f'<div class="kicker">{kicker}</div><h2>{title}</h2><p class="sub">{subtitle}</p>', unsafe_allow_html=True)

def card(label, value, note=""):
    st.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong><span>{note}</span></div>', unsafe_allow_html=True)

def theme(fig, height=340):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=8,r=8,t=28,b=8), font=dict(color="#dceaff"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(160,190,220,.12)")
    return fig

try:
    data = pd.read_csv(FUSION)
    data["video_id"] = data["video_id"].astype(str)
except Exception:
    data = pd.DataFrame()

with st.sidebar:
    st.markdown('<div class="logo">◈ LIVERA</div><div class="side-note">MULTIMODAL AI · RESEARCH CONSOLE</div>', unsafe_allow_html=True)
    page = st.radio("EXPLORE", ["Overview","Research journey","Architecture","Dataset lab","Audio intelligence","Text intelligence","Visual intelligence","Evaluation lab","Fusion engine","Video explorer","Findings & future"])
    st.markdown("---")
    st.caption("RECORDED-VIDEO RESEARCH PROTOTYPE")

if page == "Overview":
    st.markdown('<div class="hero"><div class="eyebrow">MULTIMODAL AI RESEARCH FRAMEWORK</div><h1>Understand content.<br><em>Protect digital spaces.</em></h1><p>LIVERA explores how audio, visual and textual intelligence can work together to support safer livestream environments.</p><div class="pills">AUDIO　/　VISION　/　TEXT　/　FUSION</div></div>', unsafe_allow_html=True)
    heading("PROJECT AT A GLANCE","From raw video to multimodal evidence","A transparent view of the current research prototype.")
    cols=st.columns(4)
    for col,(v,l,n) in zip(cols,[("455","LOCAL VIDEOS","Matched to official annotations"),("455 / 455","AUDIO","Extracted and verified"),("388","TRANSCRIPTS","Non-empty ASR outputs"),("2,275","VIDEO FRAMES","Five samples per video")]):
        with col: card(l,v,n)
    st.markdown('<div class="notice"><b>Research integrity</b><br>Text predicts the Textual Content annotation; vision predicts Visual Content; YAMNet screens audio events. These are different tasks. The current fusion stage does not produce a unified hate score.</div>',unsafe_allow_html=True)
    heading("THREE INTELLIGENCE STREAMS","Independent modalities","Each branch preserves its own evidence and prediction target.")
    a,b,c=st.columns(3)
    for col,tag,title,desc in [(a,"01 · AUDIO","Audio intelligence","FFmpeg → VAD → YAMNet event screening → Faster-Whisper transcription"),(b,"02 · TEXT","Text intelligence","Transcript preparation → word and character TF-IDF → balanced Logistic Regression"),(c,"03 · VISION","Visual intelligence","Five-frame sampling → HOG baseline and MobileNetV3-Small embeddings")]:
        with col: st.markdown(f'<div class="panel"><small>{tag}</small><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    if not data.empty:
        heading("INTEGRATION STATUS","455 videos connected")
        x,y,z=st.columns(3)
        x.metric("Fusion records",len(data))
        y.metric("Audio screening",int(data.audio_analysis_status.eq("SCREENING_AVAILABLE").sum()))
        z.metric("Visual predictions",int(data.visual_prediction.notna().sum()))
    else: st.warning("Fusion report not found. Run python scripts/run_multimodal_fusion.py.")

elif page=="Research journey":
    heading("RESEARCH JOURNEY","Every stage, from dataset to integrated report","A chronological record of the engineering and experiments completed.")
    stages=[
    ("01","Dataset acquisition & mapping","Official DeHate annotations aligned with 455 locally available videos. All 455 IDs matched; no split mismatches."),
    ("02","Dataset quality audit","Checked duplicates, missing values, official splits and suspicious segment timestamps."),
    ("03","Audio source verification","Probed all videos and verified audio streams, codec and sample-rate metadata."),
    ("04","Audio preprocessing","Extracted mono 16 kHz WAV audio; all 455 files passed readability checks."),
    ("05","Audio event screening","Applied VAD and YAMNet. Manual review exposed false positives, so screening is not used to discard audio."),
    ("06","Speech transcription","Faster-Whisper Base, CPU int8, VAD. 388 non-empty transcripts; 67 empty outputs retained as unavailable."),
    ("07","Text baseline","Word + character TF-IDF with balanced Logistic Regression."),
    ("08","Visual preprocessing","Extracted five temporal frames per video and generated MobileNetV3-Small embeddings."),
    ("09","Visual baselines","Compared HOG + LinearSVC with MobileNetV3 embeddings + Logistic Regression."),
    ("10","Multimodal integration","Aligned independent outputs by video ID and generated unified CSV and JSON reports.")]
    for n,t,d in stages: st.markdown(f'<div class="timeline"><b>{n}</b><div><h3>{t}</h3><p>{d}</p></div></div>',unsafe_allow_html=True)

elif page=="Architecture":
    heading("SYSTEM DESIGN","LIVERA architecture","Current implementation: recorded-video processing with independent modality branches and evidence-preserving fusion.")
    st.markdown('<div class="node">▣　RECORDED VIDEO INPUT<small>DeHate local subset · 455 videos</small></div><div class="arrow">↓ Media extraction and preprocessing</div>',unsafe_allow_html=True)
    cols=st.columns(3)
    blocks=[
    ("AUDIO STREAM",["FFmpeg · mono 16 kHz WAV","VAD / speech screening","YAMNet event screening","Faster-Whisper ASR"],"AUDIO EVENTS + TRANSCRIPT"),
    ("TEXT STREAM",["Transcript normalization","Word TF-IDF features","Character TF-IDF features","Balanced Logistic Regression"],"TEXTUAL CONTENT PREDICTION"),
    ("VISUAL STREAM",["Five sampled frames","HOG handcrafted features","MobileNetV3-Small embeddings","Logistic Regression head"],"VISUAL CONTENT PREDICTION")]
    for col,(name,steps,out) in zip(cols,blocks):
        with col:
            st.markdown(f'<div class="arch"><h4>{name}</h4>'+''.join(f'<div>{s}</div><label>↓</label>' for s in steps)+f'<strong>{out}</strong></div>',unsafe_allow_html=True)
    st.markdown('<div class="arrow">↓ Align modality outputs by video_id</div><div class="node fusion">⬡　MULTIMODAL FUSION ENGINE<small>Independent outputs · availability flags · review status</small></div><div class="arrow">↓</div><div class="node">▤　UNIFIED RESEARCH REPORT<small>CSV · JSON · dashboard explorer</small></div>',unsafe_allow_html=True)
    st.info("Fusion currently means record alignment and evidence aggregation. It is not a trained multimodal hate classifier or a calibrated combined risk score.")

elif page=="Dataset lab":
    heading("DATA ENGINEERING","Dataset lab","Official DeHate dataset and locally available research subset.")
    cols=st.columns(4)
    for col,(v,l) in zip(cols,[("6,689","OFFICIAL ANNOTATIONS"),("455","LOCAL VIDEOS"),("455 / 455","EXACT ID MATCHES"),("0","SPLIT MISMATCHES")]):
        with col: card(l,v)
    st.plotly_chart(theme(go.Figure(go.Pie(labels=["Non-hate","Explicit hate","Implicit hate"],values=[281,97,77],hole=.6))),use_container_width=True)
    st.caption("Local subset: 281 non-hate, 97 explicit hate and 77 implicit hate videos.")
    x,y=st.columns(2)
    with x: st.plotly_chart(theme(px.bar(pd.DataFrame({"Split":["Train","Validation","Test"],"Videos":[268,63,124]}),x="Split",y="Videos",text="Videos")),use_container_width=True)
    with y: st.plotly_chart(theme(px.bar(pd.DataFrame({"Modality":["Textual","Visual","Audio"],"Positive annotation flags":[134,59,77]}),x="Modality",y="Positive annotation flags",text="Positive annotation flags")),use_container_width=True)
    st.warning("Modality annotation counts may overlap. Three segment timestamp entries were flagged for review because they had zero-duration or reversed intervals.")

elif page=="Audio intelligence":
    heading("MODALITY 01","Audio intelligence","Audio extraction, acoustic screening and speech transcription.")
    cols=st.columns(4)
    for col,(v,l) in zip(cols,[("455/455","AUDIO EXTRACTED"),("16 kHz","MONO WAV TARGET"),("455/455","READABLE WAVS"),("388","NON-EMPTY TRANSCRIPTS")]):
        with col: card(l,v)
    st.markdown("**Processing sequence**")
    st.markdown("Video audio → FFmpeg extraction → mono 16 kHz PCM WAV → VAD screening → YAMNet event screening → Faster-Whisper Base")
    try:
        yam=pd.read_csv(YAMNET)
        counts=yam.audio_event_status.value_counts().rename_axis("Status").reset_index(name="Videos")
        st.plotly_chart(theme(px.bar(counts,x="Status",y="Videos",text="Videos")),use_container_width=True)
    except Exception: st.info("YAMNet screening report not found.")
    st.markdown('<div class="notice">15 clips manually reviewed; 14 usable labels and one uncertain sample excluded. Speech-present screening accuracy was 0.64 on this small sample; confusion matrix [[5, 1], [4, 4]]. This is not a full-dataset benchmark.</div>',unsafe_allow_html=True)
    st.caption("YAMNet scores are screening signals, not calibrated probabilities. Empty ASR output does not prove absence of speech or harmful content.")

elif page=="Text intelligence":
    heading("MODALITY 02","Text intelligence","Transcripts feed a separate text modality annotation classifier.")
    cols=st.columns(3)
    for col,(v,l) in zip(cols,[("388","TRANSCRIPTS AVAILABLE"),("67","EMPTY TRANSCRIPTS IN AUDIT"),("TF-IDF","WORD + CHARACTER FEATURES")]):
        with col: card(l,v)
    st.dataframe(pd.DataFrame([["Accuracy",.81,.72],["Positive precision",.38,.43],["Positive recall",.33,.23],["Positive F1",.35,.30]],columns=["Metric","Validation","Test"]),hide_index=True,use_container_width=True)
    st.markdown('<div class="notice">Target: official Textual Content annotation, not the overall Hate label. Test confusion matrix: [[67, 8], [20, 6]]. Positive-class recall is low, so many positive examples are missed.</div>',unsafe_allow_html=True)

elif page=="Visual intelligence":
    heading("MODALITY 03","Visual intelligence","From sampled frames to handcrafted and deep visual features.")
    cols=st.columns(3)
    for col,(v,l) in zip(cols,[("2,275","FRAMES EXTRACTED"),("576","EMBEDDING DIMENSIONS"),("455","VIDEO EMBEDDINGS")]):
        with col: card(l,v)
    comparison=pd.DataFrame([["HOG + LinearSVC",.61,.11,.42,.17],["MobileNetV3 + Logistic Regression",.69,.07,.17,.10]],columns=["Model","Accuracy","Positive precision","Positive recall","Positive F1"])
    st.dataframe(comparison,hide_index=True,use_container_width=True)
    st.plotly_chart(theme(px.bar(comparison.melt(id_vars="Model",var_name="Metric",value_name="Score"),x="Metric",y="Score",color="Model",barmode="group")),use_container_width=True)
    st.warning("Target: Visual Content annotation, not standalone visual hate detection. Only 59 positive samples existed in the full subset, including 12 in test. Both models remain experimental baselines.")

elif page=="Evaluation lab":
    heading("MODEL EVALUATION","What the metrics tell us","Metrics are reported per branch and per target; they are not directly interchangeable.")
    defs=[("Accuracy","Fraction of all examples classified correctly."),("Precision","Among predicted positives, fraction truly positive."),("Recall","Among actual positives, fraction detected."),("F1-score","Harmonic mean of precision and recall."),("Macro F1","Average class-wise F1, weighting classes equally."),("Confusion matrix","Counts true negatives, false positives, false negatives and true positives.")]
    cols=st.columns(2)
    for i,(t,d) in enumerate(defs):
        with cols[i%2]: st.markdown(f'<div class="panel"><h3>{t}</h3><p>{d}</p></div>',unsafe_allow_html=True)
    scores=pd.DataFrame([["Text TF-IDF + Logistic Regression",.72,.30],["Vision HOG + LinearSVC",.61,.17],["Vision MobileNetV3 + Logistic Regression",.69,.10]],columns=["Experiment","Accuracy","Positive F1"])
    st.plotly_chart(theme(px.bar(scores.melt(id_vars="Experiment",var_name="Metric",value_name="Score"),x="Experiment",y="Score",color="Metric",barmode="group")),use_container_width=True)
    st.warning("Text and vision predict different modality annotations. The audio metric comes from a small manual screening sample.")

elif page=="Fusion engine":
    heading("INTEGRATION","Multimodal fusion engine","Independent model outputs aligned by video ID.")
    if data.empty: st.error("Fusion report missing. Run python scripts/run_multimodal_fusion.py.")
    else:
        cols=st.columns(4)
        values=[("VIDEOS",len(data)),("AUDIO SCREENING",int(data.audio_analysis_status.eq("SCREENING_AVAILABLE").sum())),("TRANSCRIPTS",int(data.transcript_available.fillna(False).sum())),("VISUAL PREDICTIONS",int(data.visual_prediction.notna().sum()))]
        for col,(l,v) in zip(cols,values):
            with col: card(l,v)
        if "available_modalities" in data:
            cov=data.available_modalities.value_counts().rename_axis("Available modalities").reset_index(name="Videos")
            st.plotly_chart(theme(px.bar(cov,x="Available modalities",y="Videos",text="Videos")),use_container_width=True)
        st.dataframe(data.head(25),hide_index=True,use_container_width=True)
        st.download_button("Download unified CSV",data.to_csv(index=False).encode("utf-8-sig"),"livera_multimodal_report.csv","text/csv")

elif page=="Video explorer":
    heading("RESEARCH EXPLORER","Inspect an individual video","Select a video ID and inspect the modality outputs and original annotations.")
    if data.empty: st.error("Fusion report missing. Run the fusion script first.")
    else:
        vid=st.selectbox("Video ID",sorted(data.video_id.unique()))
        r=data.loc[data.video_id==vid].iloc[0]
        st.markdown(f'<div class="selected-id">VIDEO ID　{vid}</div>',unsafe_allow_html=True)
        a,b,c=st.columns(3)
        a.metric("Split",str(r.get("folder_split","—")))
        b.metric("Official Hate label",str(r.get("Hate","—")))
        c.metric("Review required",str(r.get("review_required","—")))
        t1,t2,t3,t4=st.tabs(["Audio","Text","Visual","Annotations"])
        with t1:
            st.write("Event status:",r.get("audio_event_status","Unavailable"))
            st.write("Speech score:",r.get("speech_score","—"))
            st.write("Music score:",r.get("music_score","—"))
            st.write("Top events:",r.get("top_audio_events","—"))
            st.caption("Audio event screening only; not an audio hate prediction.")
        with t2:
            st.write("Transcript status:",r.get("text_analysis_status","—"))
            st.write("Detected language:",r.get("language","—"))
            st.write("Language probability:",r.get("language_probability","—"))
            st.write("Text prediction:",r.get("text_prediction","—"))
            st.write("Positive-class score:",r.get("text_positive_score","—"))
            txt=r.get("text","")
            st.text_area("Transcript","" if pd.isna(txt) else str(txt),height=180,disabled=True)
            st.caption("Prediction target: Textual Content annotation.")
        with t3:
            st.write("Visual prediction:",r.get("visual_prediction","—"))
            st.write("Positive-class score:",r.get("visual_positive_score","—"))
            st.caption("Prediction target: Visual Content annotation.")
        with t4:
            for key in ["Hate","Explicit or Implicit","Hate Segment","Textual Content","Visual Content","Audio Content","Race","Gender","Religion","Sexual Orientation","Disability","Immigration","Platform"]:
                if key in r.index: st.write(f"**{key}:** {r[key]}")

elif page=="Findings & future":
    heading("RESEARCH REFLECTION","Findings, limitations and next steps","A credible research prototype makes its constraints visible.")
    st.subheader("What has been achieved")
    for x in ["All 455 local video IDs mapped to official annotations.","Audio extraction and quality verification completed for all local videos.","ASR transcription and transcript availability audit completed.","Text modality baseline trained and evaluated on held-out test data.","HOG and MobileNetV3 visual baselines compared.","Independent modality outputs integrated into a unified report."]:
        st.success(x)
    st.subheader("Current limitations")
    for x in ["The local subset contains 455 of 6,689 annotated videos.","67 videos have empty ASR transcripts; empty output is not proof of no speech.","YAMNet may confuse music and speech-like audio.","Visual positive class is underrepresented: 59 total and 12 in test.","Text and vision predict modality annotation labels, not overall hate.","Fusion aligns evidence; it is not a trained unified hate classifier.","Multilingual robustness and AI-generated content detection remain future work.","Current implementation analyses recorded videos, not live streams."]:
        st.warning(x)
    st.subheader("Future research roadmap")
    for x in ["Improve modality-specific classifiers and validate on larger balanced data.","Develop temporal audio and visual evidence aggregation.","Multilingual and code-mixed speech/text processing.","AI-generated voice, image and video detection.","Train and evaluate a calibrated multimodal hate classifier.","Extend recorded-video processing towards livestream integration."]:
        st.markdown(f'<div class="timeline"><b>→</b><div><p>{x}</p></div></div>',unsafe_allow_html=True)

st.markdown('<div class="footer">LIVERA · MULTIMODAL AI RESEARCH FRAMEWORK · RECORDED-VIDEO PROTOTYPE</div>',unsafe_allow_html=True)
