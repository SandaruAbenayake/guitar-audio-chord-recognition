"""Audio decoding and preprocessing."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import librosa
import numpy as np

from app.utils import AUDIO_CONFIG, SUPPORTED_AUDIO_FORMATS


class AudioLoadError(ValueError):
    """Raised when an audio upload cannot be decoded or validated."""


def load_audio(source: str | Path | bytes | BytesIO, sample_rate: int = AUDIO_CONFIG.sample_rate,
               mono: bool = AUDIO_CONFIG.mono, file_name: str | None = None
               ) -> tuple[np.ndarray, int]:
    """Load WAV, MP3, or FLAC as floating point audio at the requested rate.

    Librosa handles resampling and mono conversion. ``source`` may be a path,
    bytes, or a seekable in-memory upload; pass ``file_name`` for byte streams
    so that the supported container can be validated.
    """
    name = file_name or (Path(source).name if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_AUDIO_FORMATS:
        raise AudioLoadError("Unsupported audio format. Upload a WAV, MP3, or FLAC file.")
    if sample_rate <= 0:
        raise AudioLoadError("Sample rate must be greater than zero.")
    try:
        if isinstance(source, bytes):
            source = BytesIO(source)
        if hasattr(source, "seek"):
            source.seek(0)
        waveform, actual_rate = librosa.load(source, sr=sample_rate, mono=mono)
    except Exception as exc:
        raise AudioLoadError("Could not read this audio file. It may be corrupted or encoded with an unsupported codec.") from exc
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise AudioLoadError("The audio file is empty or contains invalid samples.")
    return np.asarray(waveform, dtype=np.float32), int(actual_rate)


def audio_duration(waveform: np.ndarray, sample_rate: int) -> float:
    """Return duration in seconds for a decoded waveform."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")
    return float(np.asarray(waveform).size / sample_rate)

