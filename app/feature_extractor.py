"""Deterministic feature extraction compatible with the future model contract."""

from __future__ import annotations

import librosa
import numpy as np

from app.utils import AUDIO_CONFIG, EXPECTED_FEATURE_COUNT


class FeatureExtractionError(ValueError):
    """Raised when a waveform cannot be converted to the expected features."""


def extract_features(waveform: np.ndarray, sample_rate: int = AUDIO_CONFIG.sample_rate,
                     feature_columns: list[str] | None = None,
                     duration_seconds: float = AUDIO_CONFIG.duration_seconds) -> np.ndarray:
    """Return one 56-value summary vector in the documented training order.

    Input audio is truncated or zero-padded to ``duration_seconds``. Without
    ``feature_columns`` this returns the app's default 56-value profile. With
    columns from the exported Colab feature config, values are returned in that
    exact order and the Colab full-recording normalization is applied.
    Callers should supply mono audio at 22050 Hz.
    """
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        raise FeatureExtractionError("Feature extraction requires non-empty, finite mono audio.")
    if sample_rate != AUDIO_CONFIG.sample_rate:
        raise FeatureExtractionError(
            f"Expected audio at {AUDIO_CONFIG.sample_rate} Hz, received {sample_rate} Hz."
        )
    if duration_seconds <= 0:
        raise FeatureExtractionError("Audio duration must be greater than zero.")
    if feature_columns is not None:
        # ML1 normalized each full recording before creating two-second
        # segments; match that amplitude preprocessing before cropping.
        audio = librosa.util.normalize(audio)
    target_length = int(sample_rate * duration_seconds)
    if audio.size < target_length:
        audio = np.pad(audio, (0, target_length - audio.size))
    else:
        audio = audio[:target_length]
    try:
        kwargs = {"n_fft": AUDIO_CONFIG.n_fft, "hop_length": AUDIO_CONFIG.hop_length}
        chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate, **kwargs)
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=AUDIO_CONFIG.n_mfcc, **kwargs)
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate, **kwargs)
        rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate, **kwargs)
        zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=AUDIO_CONFIG.n_fft,
                                                hop_length=AUDIO_CONFIG.hop_length)
        if feature_columns is None:
            values = np.concatenate((
                np.mean(chroma, axis=1), np.std(chroma, axis=1),
                np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
                np.array([np.mean(centroid), np.std(centroid), np.mean(rolloff),
                          np.std(rolloff), np.mean(zcr), np.std(zcr)]),
            )).astype(np.float32)
        else:
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate, **kwargs)
            rms = librosa.feature.rms(y=audio, frame_length=AUDIO_CONFIG.n_fft,
                                      hop_length=AUDIO_CONFIG.hop_length)
            # The provided Colab artifact names each scalar input explicitly.
            # Calculate by name to preserve that exact training column order.
            available = {}
            for index in range(AUDIO_CONFIG.n_mfcc):
                available[f"mfcc_{index}_mean"] = float(np.mean(mfcc[index]))
                available[f"mfcc_{index}_std"] = float(np.std(mfcc[index]))
            for index in range(12):
                available[f"chroma_{index}_mean"] = float(np.mean(chroma[index]))
            available.update({
                "spectral_centroid_mean": float(np.mean(centroid)),
                "spectral_contrast_mean": float(np.mean(contrast)),
                "rms_mean": float(np.mean(rms)),
                "zcr_mean": float(np.mean(zcr)),
            })
            unknown = [name for name in feature_columns if name not in available]
            if unknown:
                raise FeatureExtractionError("Unsupported model feature columns: " + ", ".join(unknown))
            values = np.asarray([available[name] for name in feature_columns], dtype=np.float32)
    except FeatureExtractionError:
        raise
    except Exception as exc:
        raise FeatureExtractionError("Could not extract features from this audio.") from exc
    expected_count = len(feature_columns) if feature_columns is not None else EXPECTED_FEATURE_COUNT
    if values.size != expected_count or not np.isfinite(values).all():
        raise FeatureExtractionError("Extracted features do not match the configured model input.")
    return values

