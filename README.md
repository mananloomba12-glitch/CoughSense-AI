# CoughSense AI

CoughSense AI is a beginner-friendly college Deep Learning project that
classifies a short audio recording as **Cough** or **Snore**. It combines
Librosa audio preprocessing, a small TensorFlow/Keras CNN, and a Streamlit
interface for uploaded files and live browser microphone recording.

## Features

- WAV, MP3, and OGG audio file upload with playback
- Live microphone recording and playback
- Mel Spectrogram feature extraction
- Trained binary CNN classification
- Genuine CNN prediction confidence for Cough or Snore
- Clear low-confidence and invalid-audio warnings
- Separate saved model evaluation metrics and confusion matrix
- Beginner-friendly project explanation and metric calculations in [PROJECT_REPORT.md](./PROJECT_REPORT.md)
- Educational explanation of the audio classification workflow

## Technologies used

- Python
- TensorFlow/Keras
- Librosa
- NumPy
- scikit-learn
- Matplotlib
- Streamlit
- Browser Web Audio API (live PCM/WAV recording)

## Project folder structure

```text
CoughSense-AI/
|-- app.py                 # Streamlit dashboard
|-- audio_utils.py         # Shared mono 16 kHz and Mel Spectrogram preprocessing
|-- predict.py             # Load the trained model and predict one recording
|-- train_model.py         # Build, train, and evaluate the CNN
|-- microphone_recorder.py # Connect the local browser recorder to Streamlit
|-- test_predict.py        # Focused long-recording inference regression test
|-- requirements.txt       # Python dependencies
|-- README.md
|-- components/
|   `-- microphone_recorder/
|       `-- index.html     # Capture browser PCM and encode WAV
|-- data/
|   |-- cough/             # Original cough recordings
|   |-- snore/             # Original snore recordings
|   `-- processed/         # Processed WAV clips used for training
|-- models/
|   `-- cough_snore_cnn.keras
`-- results/
    |-- test_metrics.txt
    |-- confusion_matrix.png
    `-- training_history.png
```

## Installation

Open a terminal in the project folder and create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Run the application

With the virtual environment activated:

```powershell
streamlit run app.py
```

Open the local URL shown by Streamlit. For uploaded audio, choose a WAV, MP3,
or OGG file and select **Analyze Audio**. For live recording, allow browser
microphone access, select **Record audio**, stop it, and select
**Analyze Recording**.

Microphone recording works on `localhost` or an HTTPS page. If permission is
denied, enable microphone access for the site and reload the page.

## Predict from the command line

```powershell
python predict.py "path\to\audio.wav"
```

The command prints the CNN-predicted class, confidence score, and the model
scores for both Cough and Snore.

Run the focused prediction regression test with:

```powershell
python -m unittest test_predict
```
Recordings longer than two seconds are analyzed in overlapping two-second
windows (one-second step) so a cough event near the beginning or end is not
discarded by a single center crop. The CNN's strongest cough-window score is
used to decide whether a cough event is present; recordings up to two seconds
use the same padding behavior as training.

## Model training

Place original two-class recordings in `data/cough/` and `data/snore/`. The
provided dataset already includes both original and processed audio. Training
uses the processed clips in `data/processed/cough/` and
`data/processed/snore/`.

To retrain only if genuinely necessary:

```powershell
python train_model.py
```

The script:

1. Uses the shared audio preprocessing in `audio_utils.py`.
2. Pads or center-crops each clip to two seconds.
3. Resamples it to mono 16 kHz.
4. Converts it to a 64-band Mel Spectrogram.
5. Creates source-grouped train, validation, and test splits.
6. Trains a small CNN and saves the best restored validation weights.
7. Writes a held-out test report and confusion matrix.

Cough clips are grouped by their original recording ID, preventing segments
from the same cough recording from appearing in multiple splits. Snore clips
are treated as separate source recordings.

## How live recording works

Streamlit captures a short recording in the browser. The recording is sent to
the Python backend as mono PCM WAV bytes by the small local microphone
component. It does not depend on the browser being able to decode WebM audio.
The shared `extract_mel_spectrogram()` function then applies exactly the same
preprocessing used by uploaded files and training: mono, 16 kHz, two seconds,
64 Mel bands, and 256-sample frame hop.

The CNN sigmoid output is the Snore score (class index 1); the complementary
score is Cough (class index 0). The app and command line show both scores from
the same inference function used for uploaded and microphone-recorded audio.
For long recordings, the model keeps its existing event-scanning behavior and
reports the strongest cough-window score (with its complement as the Snore
score). These are model scores, not calibrated medical probabilities.

For recordings longer than two seconds the app checks overlapping windows to
retain short cough events. Recordings up to two seconds use the same padding
behavior as training.

## Dataset sources and limitations

The current folders contain cough and snore datasets assembled for this
project. The cough files use UUID-based names and the snore files use numbered
`1_*.wav` names, indicating recordings from separate collection sources.
Use of the datasets requires checking and retaining any licenses or terms
that apply to your downloaded source files.

The classes come from different recording sources and environments. The model
can learn source or recording differences, such as microphones or background
noise, in addition to sound-class differences. Actual performance on unseen
real-world recordings may therefore differ from the held-out test metrics.
The existing split, where possible, keeps cough segments from the same source
recording together.

## Educational disclaimer

**CoughSense AI is an educational college project, not a medical diagnostic
tool.** It must not be used to diagnose disease, assess health, or replace
advice from a qualified healthcare professional.
