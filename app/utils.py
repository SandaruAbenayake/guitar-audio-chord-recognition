"""Shared application settings and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SUPPORTED_AUDIO_FORMATS = ("wav", "mp3", "flac")


@dataclass(frozen=True)
class AudioConfig:
    """Audio and feature settings that define model input compatibility."""

    sample_rate: int = 22050
    duration_seconds: float = 3.0
    mono: bool = True
    n_fft: int = 2048
    hop_length: int = 512
    n_mfcc: int = 13


AUDIO_CONFIG = AudioConfig()
FEATURE_METHOD = "librosa_summary_v1"
FEATURE_NAMES = (
    tuple(f"chroma_mean_{i}" for i in range(12))
    + tuple(f"chroma_std_{i}" for i in range(12))
    + tuple(f"mfcc_mean_{i}" for i in range(AUDIO_CONFIG.n_mfcc))
    + tuple(f"mfcc_std_{i}" for i in range(AUDIO_CONFIG.n_mfcc))
    + ("spectral_centroid_mean", "spectral_centroid_std",
       "spectral_rolloff_mean", "spectral_rolloff_std",
       "zero_crossing_rate_mean", "zero_crossing_rate_std")
)
EXPECTED_FEATURE_COUNT = len(FEATURE_NAMES)


def expected_feature_configuration() -> dict[str, Any]:
    """Return the stable, serializable feature contract for model metadata."""
    return {
        "feature_method": FEATURE_METHOD,
        "sample_rate": AUDIO_CONFIG.sample_rate,
        "audio_duration": AUDIO_CONFIG.duration_seconds,
        "mono": AUDIO_CONFIG.mono,
        "n_fft": AUDIO_CONFIG.n_fft,
        "hop_length": AUDIO_CONFIG.hop_length,
        "n_mfcc": AUDIO_CONFIG.n_mfcc,
        "feature_count": EXPECTED_FEATURE_COUNT,
        "feature_order": ["chroma_stft_mean", "chroma_stft_std", "mfcc_mean",
                          "mfcc_std", "spectral_centroid_mean",
                          "spectral_centroid_std", "spectral_rolloff_mean",
                          "spectral_rolloff_std", "zero_crossing_rate_mean",
                          "zero_crossing_rate_std"],
    }


def format_bytes(size: int) -> str:
    """Format a byte count for display."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"

