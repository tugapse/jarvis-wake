"""Defaults and model locations."""

import os
from pathlib import Path

SAMPLE_RATE = 16000
# openWakeWord scores audio in 80 ms frames (1280 samples at 16 kHz, int16).
FRAME_SAMPLES = 1280
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE

DEFAULT_MODEL = "hey_jarvis_v0.1"
DEFAULT_THRESHOLD = 0.5
# After a detection, ignore new ones for this long (one utterance keeps scoring high).
DEFAULT_COOLDOWN = 2.0

# The pretrained openWakeWord models are CC BY-NC-SA 4.0: they are downloaded on first use,
# never shipped in the wheel.
MODELS_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"
FEATURE_MODELS = ("melspectrogram.onnx", "embedding_model.onnx")
VAD_MODEL = "silero_vad.onnx"  # Silero VAD v4 (MIT), from the same release

# After the wake word: stop recording after this much silence, give up if no speech starts within
# START_TIMEOUT, never record longer than MAX_UTTERANCE.
VAD_THRESHOLD = 0.5
END_SILENCE = 1.0
START_TIMEOUT = 4.0
MAX_UTTERANCE = 20.0
# Audio kept from just before the detection, so a fast "hey jarvis, what…" keeps its first syllable.
PREROLL = 0.2

# jarvis-stt daemon
STT_URL = "http://127.0.0.1:8178"
STT_LANGUAGE = "pt"  # skips language detection and needs only one model; "auto" detects
STT_TIMEOUT = 60.0
# Whisper initial_prompt: helps it spell the name. Short, or Whisper may copy it on silence.
STT_PROMPT = "Jarvis, abre o terminal."


def models_dir() -> Path:
    """Where the ONNX models live: $JARVIS_WAKE_MODELS, else the user data folder."""
    env = os.environ.get("JARVIS_WAKE_MODELS")
    if env:
        return Path(env).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "jarvis-wake" / "models"
