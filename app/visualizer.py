"""Matplotlib visualizations for decoded guitar audio."""

from __future__ import annotations

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from app.utils import AUDIO_CONFIG


def _figure():
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    fig.patch.set_facecolor("#10151f")
    ax.set_facecolor("#10151f")
    ax.tick_params(colors="#aab4c3")
    for spine in ax.spines.values():
        spine.set_color("#344054")
    ax.xaxis.label.set_color("#aab4c3")
    ax.yaxis.label.set_color("#aab4c3")
    ax.title.set_color("#f4f7fb")
    return fig, ax


def plot_waveform(waveform: np.ndarray, sample_rate: int):
    """Build a waveform figure for a mono or multichannel signal."""
    fig, ax = _figure()
    librosa.display.waveshow(np.asarray(waveform), sr=sample_rate, ax=ax, color="#70d6c5")
    ax.set(title="Waveform", xlabel="Time (seconds)", ylabel="Amplitude")
    return fig


def plot_spectrogram(waveform: np.ndarray, sample_rate: int):
    """Build a log-frequency power spectrogram figure."""
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim > 1:
        audio = librosa.to_mono(audio)
    spec = librosa.amplitude_to_db(np.abs(librosa.stft(audio, n_fft=AUDIO_CONFIG.n_fft,
                                                       hop_length=AUDIO_CONFIG.hop_length)), ref=np.max)
    fig, ax = _figure()
    image = librosa.display.specshow(spec, sr=sample_rate, hop_length=AUDIO_CONFIG.hop_length,
                                     x_axis="time", y_axis="log", ax=ax, cmap="magma")
    ax.set(title="Spectrogram", xlabel="Time (seconds)", ylabel="Frequency (Hz)")
    fig.colorbar(image, ax=ax, format="%+2.0f dB", label="Level")
    return fig


def plot_chroma(waveform: np.ndarray, sample_rate: int):
    """Build a chroma STFT heat map."""
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim > 1:
        audio = librosa.to_mono(audio)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate,
                                         n_fft=AUDIO_CONFIG.n_fft,
                                         hop_length=AUDIO_CONFIG.hop_length)
    fig, ax = _figure()
    image = librosa.display.specshow(chroma, sr=sample_rate,
                                     hop_length=AUDIO_CONFIG.hop_length,
                                     x_axis="time", y_axis="chroma", ax=ax, cmap="viridis")
    ax.set(title="Chroma", xlabel="Time (seconds)", ylabel="Pitch class")
    fig.colorbar(image, ax=ax, label="Intensity")
    return fig

