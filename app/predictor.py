"""Model artifact loading and safe prediction integration."""

from __future__ import annotations

import json
import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.utils import (AUDIO_CONFIG, EXPECTED_FEATURE_COUNT, FEATURE_METHOD,
                       MODELS_DIR, expected_feature_configuration)


MODEL_PATH = MODELS_DIR / "chord_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
LEGACY_MODEL_PATH = MODELS_DIR / "best_model.joblib"
LEGACY_SCALER_PATH = MODELS_DIR / "scaler.joblib"
LEGACY_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
FEATURE_CONFIG_PATH = MODELS_DIR / "feature_config.json"
MISSING_MODEL_MESSAGE = "Trained model not found. Please add your trained model files to the models folder."


class ModelError(RuntimeError):
    """Raised for unavailable, invalid, or incompatible model artifacts."""


def _validate_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ModelError("Model metadata must be a JSON object.")
    required = ("project_name", "model_type", "feature_method", "sample_rate",
                "audio_duration", "feature_count", "chord_classes", "feature_configuration",
                "test_accuracy")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ModelError("Model metadata is missing required fields: " + ", ".join(missing))
    if metadata["feature_method"] != FEATURE_METHOD:
        raise ModelError("Model feature method is incompatible with this application.")
    if int(metadata["sample_rate"]) != AUDIO_CONFIG.sample_rate:
        raise ModelError("Model sample rate is incompatible with this application (expected 22050 Hz).")
    if not np.isclose(float(metadata["audio_duration"]), AUDIO_CONFIG.duration_seconds):
        raise ModelError("Model audio duration is incompatible with this application (expected 3 seconds).")
    if int(metadata["feature_count"]) != EXPECTED_FEATURE_COUNT:
        raise ModelError(f"Model metadata must declare {EXPECTED_FEATURE_COUNT} features.")
    if not isinstance(metadata["chord_classes"], list) or not metadata["chord_classes"]:
        raise ModelError("Model metadata must include a non-empty chord_classes list.")
    config = metadata["feature_configuration"]
    if config != expected_feature_configuration():
        raise ModelError("Model feature configuration does not match the application's feature contract.")
    accuracy = metadata["test_accuracy"]
    if accuracy is not None and (not np.isfinite(float(accuracy)) or not 0 <= float(accuracy) <= 1):
        raise ModelError("Model test_accuracy must be a value from 0 to 1 or null.")
    return metadata


@lru_cache(maxsize=4)
def _load_cached(model_path: str, model_mtime: int, metadata_path: str, metadata_mtime: int):
    """Cache deserialized artifacts until either artifact changes on disk."""
    del model_mtime, metadata_mtime
    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = _validate_metadata(json.load(handle))
    model = joblib.load(model_path)
    if not callable(getattr(model, "predict", None)):
        raise ModelError("The model artifact does not provide a predict method.")
    feature_count = getattr(model, "n_features_in_", None)
    if feature_count is not None and int(feature_count) != EXPECTED_FEATURE_COUNT:
        raise ModelError(f"Loaded model expects {feature_count} features; this app produces {EXPECTED_FEATURE_COUNT}.")
    model_classes = getattr(model, "classes_", None)
    if model_classes is not None and {str(label) for label in model_classes} != {
        str(label) for label in metadata["chord_classes"]
    }:
        raise ModelError("Model classes do not match the chord_classes declared in metadata.")
    return model, metadata


def load_model(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
    """Load a modern Pipeline or the separate artifact files exported from Colab."""
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    if model_path.exists():
        if not metadata_path.exists():
            raise ModelError("Model metadata file not found. Add models/model_metadata.json alongside the model.")
        try:
            return _load_cached(str(model_path.resolve()), model_path.stat().st_mtime_ns,
                                str(metadata_path.resolve()), metadata_path.stat().st_mtime_ns)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Could not load model artifacts: {exc}") from exc

    legacy_paths = (LEGACY_MODEL_PATH, LEGACY_SCALER_PATH, LEGACY_ENCODER_PATH, FEATURE_CONFIG_PATH)
    if any(path.exists() for path in legacy_paths):
        missing = [path.name for path in legacy_paths if not path.exists()]
        if missing:
            raise ModelError("Colab model files are incomplete. Missing: " + ", ".join(missing))
        try:
            stamps = tuple(path.stat().st_mtime_ns for path in legacy_paths)
            return _load_legacy_cached(*(str(path.resolve()) for path in legacy_paths), *stamps)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Could not load the Colab model artifacts: {exc}") from exc
    raise ModelError(MISSING_MODEL_MESSAGE)


@lru_cache(maxsize=4)
def _load_legacy_cached(model_path: str, scaler_path: str, encoder_path: str,
                        config_path: str, model_mtime: int, scaler_mtime: int,
                        encoder_mtime: int, config_mtime: int):
    """Load the user's classifier, scaler, label encoder, and feature config once."""
    del model_mtime, scaler_mtime, encoder_mtime, config_mtime
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    columns = config.get("feature_cols")
    sample_rate = config.get("target_sr")
    duration = config.get("segment_duration")
    if not isinstance(columns, list) or not columns or len(columns) != len(set(columns)):
        raise ModelError("feature_config.json must contain a non-empty, unique feature_cols list.")
    if int(sample_rate) != AUDIO_CONFIG.sample_rate:
        raise ModelError("Colab model sample rate is incompatible (expected 22050 Hz).")
    if not np.isfinite(float(duration)) or float(duration) <= 0:
        raise ModelError("feature_config.json segment_duration must be positive.")
    classifier = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    if not callable(getattr(classifier, "predict", None)):
        raise ModelError("best_model.joblib does not provide predict().")
    if not callable(getattr(scaler, "transform", None)):
        raise ModelError("scaler.joblib does not provide transform().")
    classes = getattr(encoder, "classes_", None)
    if classes is None:
        raise ModelError("label_encoder.joblib does not contain fitted classes.")
    count = len(columns)
    for name, artifact in (("classifier", classifier), ("scaler", scaler)):
        actual = getattr(artifact, "n_features_in_", count)
        if int(actual) != count:
            raise ModelError(f"{name} expects {actual} features but feature_config.json lists {count}.")
    scaler_columns = getattr(scaler, "feature_names_in_", None)
    if scaler_columns is not None and [str(name) for name in scaler_columns] != columns:
        raise ModelError("scaler.joblib feature order does not match feature_config.json.")
    classifier_classes = getattr(classifier, "classes_", None)
    if classifier_classes is not None:
        try:
            encoder.inverse_transform(np.asarray(classifier_classes, dtype=int))
        except Exception as exc:
            raise ModelError("Classifier classes are incompatible with label_encoder.joblib.") from exc
    model = {"classifier": classifier, "scaler": scaler, "encoder": encoder}
    metadata = {
        "artifact_format": "separate_colab_artifacts",
        "feature_count": count,
        "feature_columns": columns,
        "sample_rate": int(sample_rate),
        "audio_duration": float(duration),
        "chord_classes": [str(label) for label in classes],
    }
    # ML1's exported model has no training-label quality field. When its local
    # source metadata is available, audit the labels before allowing inference.
    label_metadata = Path(config_path).resolve().parent.parent / "dataset" / "metadata" / "guitar_chord_metadata.csv"
    def disable_for_unverified_labels(reason: str) -> None:
        metadata["prediction_ready"] = False
        metadata["training_label_warning"] = reason

    if label_metadata.exists():
        try:
            with open(label_metadata, "r", encoding="utf-8", newline="") as handle:
                labels = {row.get("chord_label", "").strip() for row in csv.DictReader(handle)}
            labels.discard("")
            if len(labels) < 2 or "Unknown" in labels:
                disable_for_unverified_labels(
                    "Chord prediction is disabled: the source metadata contains unverified or Unknown chord labels, "
                    "and ML1 may replace them with randomly generated labels. Retrain with real chord annotations."
                )
            else:
                metadata["prediction_ready"] = True
        except (OSError, csv.Error, UnicodeError):
            disable_for_unverified_labels(
                "Chord prediction is disabled because the training label metadata could not be verified."
            )
    elif config.get("training_labels_verified") is not True:
        disable_for_unverified_labels(
            "Chord prediction is disabled because this model does not include verified training-label metadata."
        )
    else:
        metadata["prediction_ready"] = True
    return model, metadata


def predict_chord(features: np.ndarray, model=None, metadata: dict[str, Any] | None = None,
                  model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH) -> dict[str, Any]:
    """Predict a chord and include probabilities only when the model supports them."""
    try:
        if model is None or metadata is None:
            model, metadata = load_model(model_path, metadata_path)
        if metadata.get("prediction_ready") is False:
            raise ModelError(metadata.get("training_label_warning", "Model training labels have not been verified."))
        vector = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if not np.isfinite(vector).all():
            raise ModelError("Feature values must all be finite numbers.")
        expected = int(metadata["feature_count"])
        if vector.shape[1] != expected:
            raise ModelError(f"Feature dimension mismatch: expected {expected} values, received {vector.shape[1]}.")
        if isinstance(model, dict) and "classifier" in model:
            scaled = model["scaler"].transform(vector)
            predicted_value = model["classifier"].predict(scaled)[0]
            label = model["encoder"].inverse_transform(np.asarray([predicted_value], dtype=int))[0]
            probability_source = model["classifier"]
        else:
            predicted_value = model.predict(vector)[0]
            label = predicted_value
            probability_source = model
        classes = [str(item) for item in metadata["chord_classes"]]
        if str(label) not in classes:
            raise ModelError("Model predicted a chord that is not listed in its metadata.")
        result = {"chord": str(label), "probability": None}
        if callable(getattr(probability_source, "predict_proba", None)):
            probabilities = np.asarray(probability_source.predict_proba(scaled if isinstance(model, dict) else vector))[0]
            raw_classes = getattr(probability_source, "classes_", classes)
            if isinstance(model, dict):
                model_classes = [str(item) for item in model["encoder"].inverse_transform(np.asarray(raw_classes, dtype=int))]
            else:
                model_classes = [str(item) for item in raw_classes]
            if probabilities.size != len(model_classes):
                raise ModelError("Model probability output does not match its classes.")
            index = model_classes.index(str(label))
            result["probability"] = float(probabilities[index])
        return result
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(f"Prediction failed: {exc}") from exc

