# CoughSense AI: Project Report

## Project overview

CoughSense AI is an educational audio-classification project. It uses a
convolutional neural network (CNN) to classify a short recording as either
**Cough** or **Snore**. The project includes audio upload and browser
microphone recording through a Streamlit app. It is not a medical diagnostic
tool.

## How a recording is processed

Training and prediction share the preprocessing functions in `audio_utils.py`:

1. Read the audio and convert it to mono at 16 kHz.
2. Pad short clips or center-crop long clips to two seconds (32,000 samples).
3. Calculate a power Mel Spectrogram with 64 Mel bands, a 1,024-sample FFT,
   and a 256-sample hop.
4. Convert power to decibels relative to the clip's peak, limit the dynamic
   range to 80 dB, then scale values into `[0, 1]`.
5. Add a channel dimension. One model input has shape `(64, 126, 1)`; a batch
   has shape `(batch_size, 64, 126, 1)`.

The waveform is not separately RMS-normalized. The spectrogram's
peak-referenced decibel conversion provides the per-clip feature scaling.
Using the same function for training, uploaded files, and microphone WAV
recordings prevents preprocessing differences between those paths.

## Model and prediction

The CNN has two convolutional layers (16 and 32 filters), each followed by
max-pooling, then global average pooling, a 32-unit dense layer, dropout, and
a one-unit sigmoid output. It is trained with Adam and binary cross-entropy.

Class indices are **Cough = 0** and **Snore = 1**. The sigmoid value is the
model's Snore score; the Cough score is `1 - Snore score`. A score of at least
0.5 for either class selects that class. These scores are useful for comparing
the two model outputs, but are not calibrated medical probabilities.

Recordings longer than two seconds are scanned in overlapping two-second
windows with a one-second step. The app uses the strongest cough-window score
to detect a cough event and reports that score and its complement. This is an
event-scanning heuristic, not a calibrated probability for the entire
recording.

## Data and training

The processed dataset contains 915 cough clips and 500 snore clips. Cough
clips are grouped by their original recording ID so clips from one source
recording cannot cross data splits. Each snore clip corresponds to a separate
original recording. The training script creates approximately 60/20/20
train, validation, and test splits using stratified group splitting.

Training uses balanced class weights, batches of 32, and up to 30 epochs.
Early stopping monitors validation loss and restores the best validation
weights. The CNN's loss and accuracy curves are saved in
`results/training_history.png`.

## Evaluation

The saved held-out test set has 283 clips: 183 cough and 100 snore. Its
confusion matrix (rows are actual classes; columns are predicted classes) is:

| Actual \ Predicted | Cough | Snore |
|---|---:|---:|
| Cough | 176 | 7 |
| Snore | 2 | 98 |

This gives:

- **Accuracy:** `(176 + 98) / 283 = 96.82%`
- **Macro precision:** `96.10%`
- **Macro recall:** `97.09%`
- **Macro F1-score:** `96.56%`

For each class, precision is `TP / (TP + FP)`, recall is
`TP / (TP + FN)`, and F1 is the harmonic mean
`2 * precision * recall / (precision + recall)`. Macro scores calculate each
metric per class and take the unweighted average. The report and confusion
matrix are saved in `results/test_metrics.txt` and
`results/confusion_matrix.png`.

As an additional spot check, five new processed clips from each class were
classified correctly. For example, `00ce5b06-..._cough_013.wav` scored 99.92%
Cough and 0.08% Snore; `1_280.wav` scored 6.50% Cough and 93.50% Snore. The
spot check is not a replacement for the held-out evaluation.

## Running and limitations

Start the app from the project folder with:

```powershell
streamlit run app.py
```

The app and command-line predictor use the same model and preprocessing.
Training can be repeated with `python train_model.py`. The saved checkpoint
was not retrained during the final checks because the existing held-out
evaluation and fresh sample predictions did not show a class-mapping or
preprocessing defect.

The datasets come from different recording sources, so the model may learn
source or microphone characteristics as well as cough/snore sound patterns.
Performance on unseen real-world recordings can differ from the held-out
results. The project is for education only and must not be used for health
decisions.
