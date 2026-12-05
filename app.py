import base64
import binascii
import logging
from pathlib import Path

import streamlit as st

from audio_utils import CLASS_NAMES
from microphone_recorder import microphone_recorder
from predict import (
    LOW_CONFIDENCE_THRESHOLD,
    load_model,
    predict_audio_with_probabilities,
)


LOGGER = logging.getLogger(__name__)


# Set the browser tab details and use a wide layout for the dashboard.
st.set_page_config(
    page_title="CoughSense AI",
    page_icon="🎧",
    layout="wide",
)


@st.cache_resource
def get_model():
    """Load the trained model once and reuse it between Streamlit reruns."""
    return load_model()


def show_prediction(audio_bytes):
    """Run the shared preprocessing and model prediction for uploaded audio."""
    try:
        model = get_model()
    except Exception:
        LOGGER.exception("Unable to load the trained cough/snore model")
        st.error("The trained model could not be loaded. Check the terminal for details.")
        return

    try:
        predicted_class, confidence, probabilities = (
            predict_audio_with_probabilities(audio_bytes, model=model)
        )
    except ValueError as error:
        LOGGER.exception("Audio could not be decoded or preprocessed")
        st.error(f"Unable to analyze this audio: {error}")
        return
    except Exception:
        LOGGER.exception("Unexpected error while predicting audio")
        st.error(
            "The audio could not be analyzed because an unexpected error occurred. "
            "Check the terminal for details."
        )
        return

    st.metric("Predicted class", predicted_class)
    st.metric("Confidence score", f"{confidence:.1%}")
    score_columns = st.columns(2)
    for column, class_name in zip(score_columns, CLASS_NAMES):
        column.metric(f"{class_name} model score", f"{probabilities[class_name]:.1%}")
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        st.warning(
            "The model is not confident about this recording. "
            "Treat the predicted class as uncertain."
        )
    else:
        st.success("The model produced a higher-confidence classification.")


# Apply a small amount of styling for a calm, professional look.
st.markdown(
    """
    <style>
        .stApp {
            background-color: #f4f7fb;
        }
        .block-container {
            max-width: 1100px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
        }
        .project-label {
            color: #167d8d;
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .project-subtitle {
            color: #526174;
            font-size: 1.05rem;
            margin-top: -0.5rem;
        }
        .section-heading {
            color: #172b4d;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Project introduction.
st.markdown('<div class="project-label">College Deep Learning Project</div>', unsafe_allow_html=True)
st.title("CoughSense AI")
st.markdown(
    '<div class="project-subtitle">'
    "Deep Learning-Based Cough and Snore Sound Classification for Health Monitoring"
    "</div>",
    unsafe_allow_html=True,
)
st.write(
    "Explore how audio classification can distinguish between cough and snore sounds."
)
st.divider()

# Keep audio upload and the current result side by side.
upload_column, result_column = st.columns([1.15, 0.85], gap="large")

with upload_column:
    st.markdown('<h3 class="section-heading">1. Upload audio</h3>', unsafe_allow_html=True)
    uploaded_audio = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "ogg"],
        help="Supported formats: WAV, MP3, and OGG.",
    )

    if uploaded_audio is not None:
        st.caption("Selected file: " + uploaded_audio.name)
        st.audio(uploaded_audio.getvalue())

    analyze_clicked = st.button(
        "Analyze Audio",
        type="primary",
        width="stretch",
        key="analyze_upload",
    )

with result_column:
    st.markdown('<h3 class="section-heading">2. Classification result</h3>', unsafe_allow_html=True)
    if analyze_clicked:
        if uploaded_audio is None:
            st.warning("Upload an audio file before selecting Analyze Audio.")
        else:
            show_prediction(uploaded_audio.getvalue())

st.divider()

# The browser recorder captures PCM and sends WAV bytes, avoiding the browser's
# WebM-to-WAV decode path in Streamlit's built-in audio_input widget.
st.markdown(
    '<h3 class="section-heading">Live Microphone Detection</h3>',
    unsafe_allow_html=True,
)
st.write("Record a short clip, stop the recording, and analyze it here.")
st.caption(
    "Allow microphone access in your browser when prompted. The recording is "
    "sent as WAV and then uses the same preprocessing as uploaded and training audio."
)
recording_value = microphone_recorder(key="live_microphone")
recorded_audio = None
recording_error = None
if isinstance(recording_value, dict):
    recording_error = recording_value.get("error")
    if recording_error:
        LOGGER.error("Browser microphone recording failed: %s", recording_error)
        st.error(
            "Microphone recording failed. Check browser microphone permission and "
            f"try again. Details: {recording_error}"
        )
    elif recording_value.get("audioBase64"):
        try:
            recorded_audio = base64.b64decode(
                recording_value["audioBase64"],
                validate=True,
            )
        except (binascii.Error, ValueError):
            LOGGER.exception("The microphone component returned invalid base64 audio")
            st.error("The recording data was invalid. Please record the clip again.")
        else:
            st.audio(recorded_audio, format="audio/wav")
            st.caption(
                "Recording ready. Play it above, then select Analyze Recording."
            )
else:
    st.caption(
        "Select Record, speak into the microphone, then select Stop recording."
    )

if st.button("Analyze Recording", type="primary", key="analyze_microphone"):
    if recording_error:
        st.warning("Fix the microphone recording error before analyzing.")
    elif recorded_audio is None:
        st.warning("Record an audio clip before selecting Analyze Recording.")
    else:
        show_prediction(recorded_audio)

st.divider()

# Explain the simple audio-classification workflow.
st.markdown('<h3 class="section-heading">How the system will work</h3>', unsafe_allow_html=True)
step_one, step_two, step_three = st.columns(3)

with step_one:
    st.markdown("**1. Provide a sound**")
    st.write("Upload WAV, MP3, or OGG audio, or record with your microphone.")

with step_two:
    st.markdown("**2. Prepare audio features**")
    st.write("Librosa converts the audio to a Mel Spectrogram.")

with step_three:
    st.markdown("**3. Classify the sound**")
    st.write("The trained CNN predicts Cough or Snore and returns a model score.")

st.divider()

# Display the saved held-out test evaluation, not values generated at prediction time.
st.markdown('<h3 class="section-heading">Model Performance</h3>', unsafe_allow_html=True)
st.write(
    "The following metrics come from the saved held-out test split produced by "
    "`train_model.py`; they are not recalculated for individual predictions."
)

metric_column, matrix_column = st.columns([0.85, 1.15], gap="large")

with metric_column:
    metrics_path = Path(__file__).resolve().parent / "results" / "test_metrics.txt"
    if metrics_path.is_file():
        st.text(metrics_path.read_text(encoding="utf-8"))
    else:
        st.error(
            "Test metrics not found. Run `python train_model.py` to generate "
            "the model and evaluation files."
        )

with matrix_column:
    confusion_matrix_path = (
        Path(__file__).resolve().parent
        / "results"
        / "confusion_matrix.png"
    )
    if confusion_matrix_path.is_file():
        st.image(
            str(confusion_matrix_path),
            caption="Held-out test confusion matrix",
            width="stretch",
        )
    else:
        st.error("Confusion matrix image not found.")

st.warning(
    "Educational audio classification project only. This is not a medical "
    "diagnostic tool and must not be used to make health decisions."
)
