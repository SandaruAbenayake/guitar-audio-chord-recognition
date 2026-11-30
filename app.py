"""Streamlit interface for local guitar audio chord recognition."""

from __future__ import annotations

import streamlit as st

from app.audio_loader import AudioLoadError, audio_duration, load_audio
from app.feature_extractor import FeatureExtractionError, extract_features
from app.predictor import ModelError, load_model, predict_chord
from app.utils import AUDIO_CONFIG, SUPPORTED_AUDIO_FORMATS, format_bytes
from app.visualizer import plot_chroma, plot_spectrogram, plot_waveform


st.set_page_config(page_title="Guitar Audio Chord Recognition", page_icon="🎸",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background: #0b0f17; color: #eef2f8; }
[data-testid="stSidebar"] { background: #101722; border-right: 1px solid #263244; }
.hero { padding: 1.5rem 1.7rem; border: 1px solid #263244; border-radius: 18px;
        background: linear-gradient(125deg, #151f2b, #102d30); margin-bottom: 1.2rem; }
.hero h1 { margin: 0 0 .35rem 0; font-size: 2.25rem; }
.hero p { color: #bac8d8; margin: 0; max-width: 780px; }
.result { padding: 1rem 1.25rem; border-radius: 14px; background: #123331;
          border: 1px solid #257f70; color: #d9fff6; font-size: 1.6rem; font-weight: 700; }
[data-testid="stMetric"] { background: #111a26; padding: .9rem 1rem; border-radius: 12px; border: 1px solid #263244; }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎸 Chord Lab")
    page = st.radio("Navigate", ["Home", "Analyze audio"], label_visibility="collapsed")
    st.divider()
    st.caption("Runs locally in your browser session. Audio is not uploaded to a remote service by this app.")

st.markdown("<div class='hero'><h1>Guitar Audio Chord Recognition</h1>"
            "<p>Explore a guitar recording through its waveform, frequency spectrum, and pitch-class energy. "
            "With compatible trained model files present, the same workspace can predict supported chords.</p></div>",
            unsafe_allow_html=True)

if page == "Home":
    st.subheader("Welcome")
    st.write("Chord recognition analyzes the sound in a recording and maps its extracted audio features to a chord label. "
             "Explore audio locally and get chord predictions when compatible trained model artifacts are present.")
    left, right = st.columns(2)
    with left:
        st.markdown("### Supported audio")
        st.write("WAV, MP3, and FLAC files. Mono and stereo uploads are accepted; analysis uses mono audio resampled to 22,050 Hz.")
        st.markdown("### Get started")
        st.write("1. Open **Analyze audio** in the sidebar.\n2. Choose a guitar recording.\n3. Listen to it and inspect the waveform, spectrogram, and chroma.\n4. Add compatible model files to `models/` when your model is ready.")
    with right:
        st.markdown("### What you can explore")
        st.write("The waveform shows amplitude over time. The spectrogram shows frequency energy. Chroma summarizes energy across the twelve pitch classes.")
        st.info("The app checks the model artifacts and their training labels in `models/` when you analyze audio. It displays a chord only when the artifacts are compatible and training labels are verified.")
        st.warning("The supplied ML1 notebook generated random chord targets because its source labels were all `Unknown`. This app blocks chord results from those artifacts; audio playback and visualizations remain available.")
else:
    st.subheader("Analyze a recording")
    upload = st.file_uploader("Choose an audio file", type=list(SUPPORTED_AUDIO_FORMATS),
                              help="Accepted formats: WAV, MP3, FLAC")
    if upload is not None:
        ext = upload.name.rsplit(".", 1)[-1].lower() if "." in upload.name else ""
        if ext not in SUPPORTED_AUDIO_FORMATS:
            st.error("Unsupported format. Please upload a WAV, MP3, or FLAC file.")
        else:
            raw_bytes = upload.getvalue()
            st.audio(raw_bytes, format=f"audio/{'mpeg' if ext == 'mp3' else ext}")
            try:
                with st.spinner("Decoding audio and preparing visualizations…"):
                    waveform, sample_rate = load_audio(raw_bytes, file_name=upload.name)
                    duration = audio_duration(waveform, sample_rate)
                st.markdown(f"**File:** {upload.name}")
                metric_a, metric_b, metric_c = st.columns(3)
                metric_a.metric("File size", format_bytes(len(raw_bytes)))
                metric_b.metric("Duration", f"{duration:.2f} sec")
                metric_c.metric("Analysis sample rate", f"{sample_rate:,} Hz")
                st.caption("The source audio is resampled to the configured analysis rate before visualization and prediction.")

                st.markdown("### Audio visualizations")
                tab_wave, tab_spec, tab_chroma = st.tabs(["Waveform", "Spectrogram", "Chroma"])
                with tab_wave:
                    st.pyplot(plot_waveform(waveform, sample_rate), use_container_width=True)
                with tab_spec:
                    st.pyplot(plot_spectrogram(waveform, sample_rate), use_container_width=True)
                with tab_chroma:
                    st.pyplot(plot_chroma(waveform, sample_rate), use_container_width=True)

                st.markdown("### Chord prediction")
                try:
                    with st.spinner("Checking model compatibility and analyzing features…"):
                        model, metadata = load_model()
                        if metadata.get("prediction_ready") is False:
                            raise ModelError(metadata["training_label_warning"])
                        features = extract_features(
                            waveform,
                            sample_rate,
                            feature_columns=metadata.get("feature_columns"),
                            duration_seconds=metadata.get("audio_duration", AUDIO_CONFIG.duration_seconds),
                        )
                        prediction = predict_chord(features, model, metadata)
                    st.markdown(f"<div class='result'>Predicted chord: {prediction['chord']}</div>",
                                unsafe_allow_html=True)
                    if prediction["probability"] is not None:
                        st.caption(f"Model probability: {prediction['probability']:.1%}")
                except ModelError as exc:
                    if str(exc).startswith("Trained model not found"):
                        st.info(str(exc))
                    elif str(exc).startswith("Chord prediction is disabled"):
                        st.warning(str(exc))
                    else:
                        st.error(str(exc))
                except FeatureExtractionError as exc:
                    st.error(f"Feature extraction failed: {exc}")
            except AudioLoadError as exc:
                st.error(str(exc))
            except Exception as exc:  # Keep a problematic upload from breaking the app.
                st.error(f"This file could not be analyzed: {exc}")

st.divider()
st.caption("Audio is resampled to 22,050 Hz. Model feature extraction follows its exported configuration when prediction is enabled.")
