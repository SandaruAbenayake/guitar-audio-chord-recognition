# Model artifacts

The app supports either of the following artifact layouts. Trained binaries are not included in this repository.

## Current Colab export

The local app detects and loads these four files together:

- `best_model.joblib` — fitted sklearn classifier (the supplied artifact is a `RandomForestClassifier`).
- `scaler.joblib` — fitted scaler applied before classifier inference.
- `label_encoder.joblib` — fitted encoder mapping classifier IDs to chord labels.
- `feature_config.json` — ordered feature names, target sample rate, and segment duration.

The current `feature_config.json` defines 42 features in this order: MFCC means and standard deviations for coefficients 0 through 12, chroma means for pitch classes 0 through 11, spectral centroid mean, spectral contrast mean, RMS mean, and zero-crossing-rate mean. It specifies a 22,050 Hz sample rate and a 2-second segment. The app extracts features by the names and order in that config, scales the vector with `scaler.joblib`, predicts the encoded class, and decodes it with `label_encoder.joblib`.

If a local `dataset/metadata/guitar_chord_metadata.csv` is present, the app checks it and blocks prediction when labels are unverified or `Unknown`. Without that file, set `training_labels_verified` to `true` in `feature_config.json` only after confirming the model was trained with real chord annotations. Do not use synthetic labels or report their accuracy as chord-recognition performance.

The feature config must include:

```json
{
  "feature_cols": ["mfcc_0_mean", "mfcc_0_std"],
  "target_sr": 22050,
  "segment_duration": 2.0
}
```

The shown feature list is abbreviated; keep the full ordered list exported by your training code. The model and scaler input dimensions must equal the number of names in `feature_cols`. The extractor uses FFT size 2048 and hop length 512 for the Librosa features. If the training code used different settings or feature calculations, update it to export those settings and align the local extractor before relying on predictions.

## Alternate Pipeline export

The app also accepts `chord_model.joblib` with `model_metadata.json`. This is intended for an sklearn-compatible Pipeline such as `StandardScaler` + `SVC` using the 56-feature configuration documented in the project README. Metadata must declare the project/model fields, `feature_method`, `sample_rate`, `audio_duration`, `feature_count`, `chord_classes`, `feature_configuration`, and `test_accuracy` (a fraction from 0 to 1, or `null`). The app validates compatibility before predicting.

Model files are loaded only when a prediction is requested and cached until their files change. Model artifacts are ignored by Git because trained binaries can be large and should be managed intentionally.
