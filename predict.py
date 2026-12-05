"""Predict Cough or Snore for a WAV file using the trained CNN."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from audio_utils import (
    CLASS_NAMES,
    SAMPLE_RATE,
    TARGET_SAMPLES,
    extract_mel_spectrogram,
    load_audio,
)


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "cough_snore_cnn.keras"
LOW_CONFIDENCE_THRESHOLD = 0.60


def load_model():
    """Load the trained model and report clearly if it is missing."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run train_model.py first."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def predict_audio_with_probabilities(audio_source, model=None):
    """Return the predicted class, confidence, and class scores for an audio clip."""
    if model is None:
        model = load_model()

    audio = load_audio(audio_source, fit_duration=False)
    if len(audio) <= TARGET_SAMPLES:
        windows = [audio]
    else:
        window_step = SAMPLE_RATE
        last_start = len(audio) - TARGET_SAMPLES
        starts = list(range(0, last_start + 1, window_step))
        if starts[-1] != last_start:
            starts.append(last_start)
        windows = [
            audio[start : start + TARGET_SAMPLES]
            for start in starts
        ]
        windows = [window for window in windows if np.any(window)]
        if not windows:
            raise ValueError("The audio contains only silence.")

    features = np.stack(
        [extract_mel_spectrogram(window) for window in windows],
        axis=0,
    )
    snore_probabilities = np.asarray(
        model.predict(features, verbose=0),
        dtype=np.float32,
    ).reshape(-1)
    if snore_probabilities.size != len(windows):
        raise ValueError("The model returned an unexpected number of predictions.")
    if (
        not np.isfinite(snore_probabilities).all()
        or np.any(snore_probabilities < 0.0)
        or np.any(snore_probabilities > 1.0)
    ):
        raise ValueError("The model returned invalid class probabilities.")

    cough_probability = float(np.max(1.0 - snore_probabilities))
    snore_probability = 1.0 - cough_probability

    if cough_probability >= 0.5:
        predicted_class = CLASS_NAMES[0]
        confidence = cough_probability
    else:
        predicted_class = CLASS_NAMES[1]
        confidence = snore_probability

    probabilities = {
        CLASS_NAMES[0]: cough_probability,
        CLASS_NAMES[1]: snore_probability,
    }
    return predicted_class, confidence, probabilities


def predict_audio(audio_source, model=None):
    """Return a class and confidence, scanning overlapping long-recording windows."""
    predicted_class, confidence, _ = predict_audio_with_probabilities(
        audio_source,
        model=model,
    )
    return predicted_class, confidence


def main():
    parser = argparse.ArgumentParser(
        description="Classify a WAV file as Cough or Snore."
    )
    parser.add_argument("audio_file", type=Path, help="Path to a WAV file")
    arguments = parser.parse_args()

    if not arguments.audio_file.is_file():
        raise FileNotFoundError(f"Audio file not found: {arguments.audio_file}")
    if arguments.audio_file.suffix.lower() != ".wav":
        raise ValueError("Please provide a WAV file.")

    predicted_class, confidence, probabilities = predict_audio_with_probabilities(
        arguments.audio_file
    )
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.1%}")
    print(
        "Model scores: "
        f"Cough={probabilities[CLASS_NAMES[0]]:.1%}, "
        f"Snore={probabilities[CLASS_NAMES[1]]:.1%}"
    )


if __name__ == "__main__":
    main()
