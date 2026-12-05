"""Train and evaluate a simple Cough vs Snore CNN."""

import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

from audio_utils import CLASS_NAMES, extract_mel_spectrogram


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_PATH = PROJECT_DIR / "models" / "cough_snore_cnn.keras"
RESULTS_DIR = PROJECT_DIR / "results"
RANDOM_SEED = 42


def load_dataset():
    """Load Mel Spectrograms, class labels, and original-recording group IDs."""
    features = []
    labels = []
    groups = []

    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = DATA_DIR / class_name.lower()
        audio_paths = sorted(class_dir.glob("*.wav"))
        if not audio_paths:
            raise FileNotFoundError(f"No WAV files found in {class_dir}")

        for audio_path in audio_paths:
            features.append(extract_mel_spectrogram(audio_path))
            labels.append(label)

            if class_name == "Cough":
                # All extracted events from the same source recording stay together.
                match = re.fullmatch(r"(.+)_cough_\d+", audio_path.stem)
                if match is None:
                    raise ValueError(f"Unexpected cough clip name: {audio_path.name}")
                groups.append(f"cough:{match.group(1)}")
            else:
                # Each snore WAV is a separate source recording in this dataset.
                groups.append(f"snore:{audio_path.stem}")

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups),
    )


def split_by_source_group(features, labels, groups):
    """Create 60/20/20 train/validation/test splits without source leakage."""
    outer_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    train_validation_indices, test_indices = next(
        outer_splitter.split(features, labels, groups)
    )

    inner_splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    relative_train_indices, relative_validation_indices = next(
        inner_splitter.split(
            features[train_validation_indices],
            labels[train_validation_indices],
            groups[train_validation_indices],
        )
    )
    train_indices = train_validation_indices[relative_train_indices]
    validation_indices = train_validation_indices[relative_validation_indices]

    train_groups = set(groups[train_indices])
    validation_groups = set(groups[validation_indices])
    test_groups = set(groups[test_indices])
    if (
        train_groups & validation_groups
        or train_groups & test_groups
        or validation_groups & test_groups
    ):
        raise RuntimeError("Source recording leakage detected between data splits.")

    for split_name, indices in (
        ("training", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        if set(labels[indices]) != {0, 1}:
            raise RuntimeError(f"The {split_name} split does not contain both classes.")

    return train_indices, validation_indices, test_indices


def build_model(input_shape):
    """Build a small CNN for the two-dimensional Mel Spectrogram inputs."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.GlobalAveragePooling2D(),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    print("Loading audio and extracting Mel Spectrograms...")
    features, labels, groups = load_dataset()
    print(f"Loaded {len(labels)} clips with feature shape {features.shape[1:]}.")

    train_indices, validation_indices, test_indices = split_by_source_group(
        features, labels, groups
    )
    print(
        "Split sizes: "
        f"train={len(train_indices)}, "
        f"validation={len(validation_indices)}, "
        f"test={len(test_indices)}"
    )
    print(
        "Training class counts: "
        f"Cough={(labels[train_indices] == 0).sum()}, "
        f"Snore={(labels[train_indices] == 1).sum()}"
    )

    # Give more training weight to whichever class has fewer clips after splitting.
    training_class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=labels[train_indices],
    )
    class_weights = {
        class_id: float(weight)
        for class_id, weight in enumerate(training_class_weights)
    }

    model = build_model(features.shape[1:])
    model.summary()
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        features[train_indices],
        labels[train_indices],
        validation_data=(
            features[validation_indices],
            labels[validation_indices],
        ),
        epochs=30,
        batch_size=32,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=1,
    )

    # Evaluate once on the held-out test groups.
    test_probabilities = model.predict(features[test_indices], verbose=0).ravel()
    test_predictions = (test_probabilities >= 0.5).astype(np.int64)
    test_labels = labels[test_indices]

    accuracy = accuracy_score(test_labels, test_predictions)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        test_labels,
        test_predictions,
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        test_labels,
        test_predictions,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        zero_division=0,
    )
    matrix = confusion_matrix(test_labels, test_predictions, labels=[0, 1])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)

    # Save training and validation accuracy/loss plots.
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "training_history.png", dpi=150)
    plt.close(figure)

    # Save the held-out test confusion matrix.
    figure, axis = plt.subplots(figsize=(5, 5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=list(CLASS_NAMES),
    )
    display.plot(ax=axis, cmap="Blues", colorbar=False)
    axis.set_title("Test Confusion Matrix")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(figure)

    summary = (
        f"Test accuracy: {accuracy:.4f}\n"
        f"Macro precision: {macro_precision:.4f}\n"
        f"Macro recall: {macro_recall:.4f}\n"
        f"Macro F1-score: {macro_f1:.4f}\n\n"
        "Per-class test report (Cough, Snore):\n"
        f"{report}\n"
        "Confusion matrix (rows=true, columns=predicted; Cough, Snore):\n"
        f"{matrix}\n"
    )
    (RESULTS_DIR / "test_metrics.txt").write_text(summary, encoding="utf-8")

    print("\nHeld-out test results")
    print(summary)
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved graphs and metrics: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
