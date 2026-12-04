import wave
from pathlib import Path

import numpy as np
import pytest

from jarvis_wake import config
from jarvis_wake.cli import load_wav
from jarvis_wake.models import model_path


def test_model_path_by_name(tmp_path):
    assert model_path("hey_jarvis_v0.1", tmp_path) == tmp_path / "hey_jarvis_v0.1.onnx"
    assert model_path("x.onnx", tmp_path) == tmp_path / "x.onnx"


def test_models_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_WAKE_MODELS", str(tmp_path))
    assert config.models_dir() == tmp_path


def _write(path: Path, data: np.ndarray, rate: int, channels: int = 1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.astype(np.int16).tobytes())


def test_load_wav_resamples_and_downmixes(tmp_path):
    stereo = np.zeros((48000, 2), dtype=np.int16)
    stereo[:, 0] = 1000
    stereo[:, 1] = 3000
    path = tmp_path / "a.wav"
    _write(path, stereo.reshape(-1), 48000, channels=2)
    audio = load_wav(path)
    assert audio.dtype == np.int16
    assert len(audio) == 16000
    assert int(audio[100]) == 2000


models_ready = (config.models_dir() / "hey_jarvis_v0.1.onnx").exists()


@pytest.mark.skipif(not models_ready, reason="models not downloaded")
def test_silence_scores_low():
    from jarvis_wake.detector import WakeDetector

    det = WakeDetector()
    silence = np.zeros(config.FRAME_SAMPLES, dtype=np.int16)
    assert max(det.score(silence) for _ in range(30)) < 0.1
    with pytest.raises(ValueError):
        det.score(np.zeros(10, dtype=np.int16))
