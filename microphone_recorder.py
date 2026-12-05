"""Browser microphone recorder that sends a PCM WAV recording to Streamlit."""

from pathlib import Path
from typing import Any

from streamlit.components.v1 import declare_component


_COMPONENT = declare_component(
    "coughsense_microphone_recorder",
    path=Path(__file__).resolve().parent / "components" / "microphone_recorder",
)


def microphone_recorder(key: str) -> dict[str, Any] | None:
    """Return a WAV recording or a browser-side recording error."""
    return _COMPONENT(key=key, default=None)
