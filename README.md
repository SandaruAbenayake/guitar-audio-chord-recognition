# Guitar Audio Chord Recognition

A local Streamlit application for inspecting guitar recordings and integrating a separately trained chord classifier. Upload WAV, MP3, or FLAC audio to listen to it and view waveform, spectrogram, and chroma plots. This repository contains the local application only; training notebooks, datasets, and trained model binaries are excluded. Predictions require compatible model artifacts and verified training labels.

## Features

- Local browser interface for supported audio uploads.
- Audio decoding, mono conversion, and resampling for consistent analysis.
- File name, size, duration, and analysis sample rate display.
- Matplotlib waveform, spectrogram, and chroma visualizations.
- Optional sklearn-compatible model loading, metadata checks, and prediction.
- Probability display only if the loaded estimator exposes `predict_proba`.

## Technology

Python 3, Streamlit, Librosa, NumPy, SoundFile, SciPy, Matplotlib, Joblib, and scikit-learn.

## Project structure

```text
.
├── app.py
├── requirements.txt
├── app/
│   ├── audio_loader.py
│   ├── feature_extractor.py
│   ├── predictor.py
│   ├── utils.py
│   └── visualizer.py
├── assets/README.md
├── models/README.md
└── samples/README.md
```

## Install on macOS

Install Python 3 if needed, then open Terminal in the project directory and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

Streamlit prints a local URL to open in your browser. Choose **Analyze audio**, upload a WAV, MP3, or FLAC recording, and inspect its player and visualizations. Audio decoding errors and unsupported formats are reported in the page. The app can visualize recordings before any model is installed.

## Audio preprocessing

Librosa decodes accepted files, converts stereo audio to mono, and resamples it to 22,050 Hz. Duration and all analysis are based on this processed waveform. Feature extraction takes the first three seconds, padding short clips with zeroes and truncating longer clips. The original upload is used for playback.

## Feature extraction and compatibility

The current compatibility profile is centralized in `app/utils.py`: 22,050 Hz, 3 seconds, mono, FFT size 2048, hop length 512, and 13 MFCC coefficients. `extract_features` returns 56 float values in this exact order:

1. Chroma STFT mean (12), then standard deviation (12).
2. MFCC mean (13), then standard deviation (13).
3. Spectral centroid mean and standard deviation.
4. Spectral rolloff mean and standard deviation.
5. Zero crossing rate mean and standard deviation.

The matching expected configuration is described in `models/README.md`. A model trained using different settings, feature order, or preprocessing is rejected. Update the app contract and retrain/export matching metadata together if settings ever change.

## Add trained model files later

The app accepts a Colab export of `best_model.joblib`, `scaler.joblib`, `label_encoder.joblib`, and `feature_config.json`. The config specifies feature order, sample rate, and segment duration. The app extracts the configured features and validates the scaler, classifier, and label encoder before prediction. Add `training_labels_verified: true` to the config only after confirming that training used real chord annotations. When a local `dataset/metadata/guitar_chord_metadata.csv` exists, the app also checks it and blocks predictions if its labels are unverified or `Unknown`.

The app also supports an sklearn-compatible Pipeline (initially `StandardScaler` + `SVC`) exported as `models/chord_model.joblib` with `models/model_metadata.json`, using the original 56-feature profile. Keep the model artifacts, feature order, and audio preprocessing aligned with the profile used during training. See `models/README.md` for both layouts.

When model artifacts are missing or incompatible, or their training labels are unverified, the app remains useful for playback and visual analysis and reports why it cannot show a chord prediction.

## Current limitations

- The local app does not train models, prepare datasets, or include Colab notebooks.
- Prediction quality depends on the validity of the supplied training labels and evaluation split.
- Predictions use the segment duration specified in the model feature config (currently two seconds), padding short recordings and truncating long ones.
- MP3 decoding depends on the local codec support available through Librosa's audio backend.
