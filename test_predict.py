import unittest
from unittest.mock import patch

import numpy as np

from audio_utils import SAMPLE_RATE
from predict import predict_audio, predict_audio_with_probabilities


class CoughEventModel:
    def __init__(self):
        self.window_count = 0

    def predict(self, features, verbose=0):
        self.window_count = len(features)
        cough_window = features[:, 0] > 0.5
        snore_probability = np.where(cough_window, 0.02, 0.99)
        return snore_probability[:, np.newaxis]


class ConstantModel:
    def __init__(self, snore_probability):
        self.snore_probability = snore_probability

    def predict(self, features, verbose=0):
        return np.full((len(features), 1), self.snore_probability, dtype=np.float32)


class PredictAudioTests(unittest.TestCase):
    def test_long_recording_scans_for_cough_near_start(self):
        audio = np.full(SAMPLE_RATE * 4, 0.01, dtype=np.float32)
        audio[int(0.2 * SAMPLE_RATE) : int(0.4 * SAMPLE_RATE)] = 0.9
        model = CoughEventModel()

        with patch(
            "predict.extract_mel_spectrogram",
            side_effect=lambda window: np.array([np.max(window)], dtype=np.float32),
        ):
            prediction = predict_audio(audio, model=model)

        self.assertEqual(prediction[0], "Cough")
        self.assertAlmostEqual(prediction[1], 0.98)
        self.assertEqual(model.window_count, 3)

    def test_class_scores_follow_sigmoid_snore_probability(self):
        audio = np.ones(SAMPLE_RATE, dtype=np.float32)

        with patch(
            "predict.extract_mel_spectrogram",
            return_value=np.zeros((64, 126, 1), dtype=np.float32),
        ):
            cough_result = predict_audio_with_probabilities(
                audio,
                model=ConstantModel(0.2),
            )
            snore_result = predict_audio_with_probabilities(
                audio,
                model=ConstantModel(0.8),
            )

        self.assertEqual(cough_result[0], "Cough")
        self.assertAlmostEqual(cough_result[2]["Cough"], 0.8)
        self.assertAlmostEqual(cough_result[2]["Snore"], 0.2)
        self.assertEqual(snore_result[0], "Snore")
        self.assertAlmostEqual(snore_result[2]["Cough"], 0.2)
        self.assertAlmostEqual(snore_result[2]["Snore"], 0.8)
        predicted_class, confidence = predict_audio(
            audio,
            model=ConstantModel(0.8),
        )
        self.assertEqual(predicted_class, "Snore")
        self.assertAlmostEqual(confidence, 0.8)


if __name__ == "__main__":
    unittest.main()
