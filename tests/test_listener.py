from pathlib import Path

import numpy as np
import pytest

from jarvis_wake import config
from jarvis_wake.cli import load_wav
from jarvis_wake.listener import WakeListener, strip_wake_words
from jarvis_wake.stt import SttClient, SttUnavailable, wav_bytes

DATA = Path(__file__).parent / "data"
# "O Jarvis disse que já está tudo pronto…" (must not wake), then "Hey Jarvis." (English voice),
# then "Qual é a previsão do tempo para Lisboa amanhã?" (PT-PT voice). Made with Piper TTS.
SAMPLE = DATA / "hey_jarvis_then_pt.wav"
models_ready = (config.models_dir() / "hey_jarvis_v0.1.onnx").exists() and \
    (config.models_dir() / "silero_vad.onnx").exists()


@pytest.mark.parametrize("raw, expected", [
    ("Hey Jarvis, que horas são?", "Que horas são?"),
    ("jarvis abre o terminal", "Abre o terminal"),
    ("Ei, Jarvis. Liga a luz.", "Liga a luz."),
    ("Que horas são?", "Que horas são?"),
    ("O Jarvis disse olá", "O Jarvis disse olá"),
    ("Jarvis.", ""),
])
def test_strip_wake_words(raw, expected):
    assert strip_wake_words(raw) == expected


def test_wav_bytes_roundtrip(tmp_path):
    audio = (np.sin(np.arange(16000) / 10) * 1000).astype(np.int16)
    path = tmp_path / "x.wav"
    path.write_bytes(wav_bytes(audio))
    assert np.array_equal(load_wav(path), audio)


def test_unavailable_message():
    client = SttClient("http://127.0.0.1:9", timeout=1)
    with pytest.raises(SttUnavailable, match="jarvis-stt serve"):
        client.health()


class FakeStt:
    def __init__(self):
        self.calls = []
        self.warmups = 0

    def warmup(self, language=None):
        self.warmups += 1
        return {"status": "loading"}

    def transcribe(self, audio, language=None):
        self.calls.append(len(audio) / config.SAMPLE_RATE)
        return {"text": "Hey Jarvis, qual é a previsão do tempo?", "language": "pt"}


@pytest.mark.skipif(not models_ready, reason="models not downloaded")
def test_wake_record_transcribe_from_file():
    stt = FakeStt()
    events = []
    listener = WakeListener(stt=stt, beep=False, on_event=lambda n, i: events.append(n))
    listener.start_audio(load_wav(SAMPLE))
    try:
        utt = listener.wait()
        assert utt is not None
        assert utt.text == "Qual é a previsão do tempo?"
        assert utt.wake_score > 0.5
        # one utterance: the command (≈3 s), cut after ~1 s of silence, not the whole file
        assert 2.0 < utt.audio_seconds < 6.0
        assert events.count("wake") == 1  # "O Jarvis disse…" did not wake it
        assert stt.warmups == 1
        assert listener.wait() is None  # end of the file, no second wake
    finally:
        listener.close()


@pytest.mark.skipif(not models_ready, reason="models not downloaded")
def test_follow_up_without_speech_returns_none():
    listener = WakeListener(stt=FakeStt(), beep=False)
    listener.start_audio(np.zeros(16000 * 3, dtype=np.int16), tail_silence=0)
    try:
        assert listener.wait(follow_up=1.0) is None
    finally:
        listener.close()
