"""Shared audio loading and Mel Spectrogram preprocessing."""

import io
from pathlib import Path

import librosa
import numpy as np


SAMPLE_RATE = 16000
AUDIO_SECONDS = 2
TARGET_SAMPLES = SAMPLE_RATE * AUDIO_SECONDS
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256
CLASS_NAMES = ("Cough", "Snore")


def load_audio(audio_source, fit_duration=True):
    """Load mono 16 kHz audio and optionally pad or center-crop it to two seconds."""
    if isinstance(audio_source, (bytes, bytearray)):
        source = io.BytesIO(audio_source)
    elif hasattr(audio_source, "read"):
        source = audio_source
        source.seek(0)
    elif isinstance(audio_source, np.ndarray):
        source = audio_source
    else:
        source = Path(audio_source)

    if isinstance(source, np.ndarray):
        if source.ndim != 1:
            raise ValueError("Audio arrays must be mono and one-dimensional.")
        audio = source
    else:
        try:
            audio, _ = librosa.load(source, sr=SAMPLE_RATE, mono=True)
        except (OSError, RuntimeError, ValueError, EOFError) as error:
            raise ValueError(
                "The audio could not be decoded. Please use a valid audio file or recording."
            ) from error

    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("The audio is empty or invalid.")
    if not np.any(audio):
        raise ValueError("The audio contains only silence.")

    if fit_duration:
        if len(audio) < TARGET_SAMPLES:
            missing = TARGET_SAMPLES - len(audio)
            audio = np.pad(audio, (missing // 2, missing - missing // 2))
        elif len(audio) > TARGET_SAMPLES:
            start = (len(audio) - TARGET_SAMPLES) // 2
            audio = audio[start : start + TARGET_SAMPLES]

    return audio.astype(np.float32)


def extract_mel_spectrogram(audio_source):
    """Convert an audio path or uploaded audio bytes into a normalized Mel Spectrogram."""
    audio = load_audio(audio_source)
    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=0,
        fmax=SAMPLE_RATE // 2,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max, top_db=80.0)
    normalized = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)
    return normalized.astype(np.float32)[..., np.newaxis]
