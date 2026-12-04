"""Wake word → record until silence → transcribe.

Typical use (this is what Jarvis does):

    with WakeListener(stt=SttClient(url)) as listener:
        follow_up = 0
        while True:
            utt = listener.wait(follow_up=follow_up)   # blocks; None = follow-up window passed
            if utt is None:
                follow_up = 0
                continue
            answer(utt.text)                           # speak; wait() isn't running meanwhile
            follow_up = 8

The microphone stays open, but audio is only looked at inside ``wait()``. Whatever was captured
between two calls (e.g. Jarvis speaking) is thrown away, so detection is naturally paused while
the caller answers.
"""

import collections
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from jarvis_wake import config
from jarvis_wake.detector import WakeDetector
from jarvis_wake.models import ensure_models
from jarvis_wake.stt import SttClient
from jarvis_wake.vad import SileroVAD

# "hey jarvis, …" at the start of a transcript (the pre-roll can catch the end of the wake word)
_WAKE_PREFIX = re.compile(
    r"^\s*(?:(?:hey|hei|ei|eh|olá|ola|oi|ok|okay)[\s,.!]+)?(?:jarvis|j[aá]rvis|djarvis)\b[\s,.!?:;-]*",
    re.IGNORECASE)


def strip_wake_words(text: str) -> str:
    stripped = _WAKE_PREFIX.sub("", text, count=1).strip()
    if stripped and stripped != text.strip():
        stripped = stripped[0].upper() + stripped[1:]
    return stripped


@dataclass
class Utterance:
    text: str                       # transcript without a leading "hey jarvis"
    raw_text: str                   # transcript as the STT returned it
    language: str | None
    audio_seconds: float
    wake_score: float | None        # None when it came from a follow-up window
    stt: dict = field(default_factory=dict)


Event = Callable[[str, dict], None]


class _FileStream:
    """Stands in for the sounddevice stream when the audio comes from a file."""

    def stop(self):
        pass

    def close(self):
        pass


class WakeListener:
    """Owns the microphone, the wake word detector and the VAD; asks jarvis-stt for the text."""

    def __init__(self, stt: SttClient | None = None, model: str = config.DEFAULT_MODEL,
                 threshold: float = config.DEFAULT_THRESHOLD, device=None, beep: bool = True,
                 models_dir: Path | None = None, on_event: Event | None = None,
                 end_silence: float = config.END_SILENCE, start_timeout: float = config.START_TIMEOUT,
                 max_utterance: float = config.MAX_UTTERANCE, vad_threshold: float = config.VAD_THRESHOLD):
        self.stt = stt
        self.threshold = threshold
        self.device = device
        self.beep = beep
        self.end_silence = end_silence
        self.start_timeout = start_timeout
        self.max_utterance = max_utterance
        self.vad_threshold = vad_threshold
        self._on_event = on_event or (lambda name, info: None)
        self.detector = WakeDetector(model, models_dir)
        self.vad = SileroVAD(ensure_models(model, models_dir, vad=True)["vad"])
        self._frames: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=int(30 / config.FRAME_SECONDS))
        self._stream = None
        self._stop = threading.Event()

    # -- microphone ----------------------------------------------------------------------------

    def start(self) -> "WakeListener":
        import sounddevice as sd

        def on_audio(indata, _frames, _time, status):
            try:
                self._frames.put_nowait(indata[:, 0].copy())
            except queue.Full:  # nobody is listening right now (e.g. Jarvis is speaking)
                pass

        device = int(self.device) if isinstance(self.device, str) and self.device.isdigit() else self.device
        self._stream = sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="int16",
                                      blocksize=config.FRAME_SAMPLES, device=device, callback=on_audio)
        self._stream.start()
        return self

    def start_audio(self, audio: np.ndarray, tail_silence: float = 3.0) -> "WakeListener":
        """Use recorded 16 kHz int16 audio instead of the microphone (tests, `listen --file`)."""
        audio = np.concatenate([audio.astype(np.int16),
                                np.zeros(int(tail_silence * config.SAMPLE_RATE), dtype=np.int16)])

        def feed():
            for i in range(0, len(audio) - config.FRAME_SAMPLES + 1, config.FRAME_SAMPLES):
                while not self._stop.is_set():
                    try:
                        self._frames.put(audio[i:i + config.FRAME_SAMPLES], timeout=0.2)
                        break
                    except queue.Full:
                        continue
            self._file_done.set()

        self._file_done = threading.Event()
        self._stream = _FileStream()
        threading.Thread(target=feed, daemon=True).start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    @property
    def finished(self) -> bool:
        """True when the audio came from ``start_audio()`` and all of it was read."""
        return isinstance(self._stream, _FileStream) and self._file_done.is_set() and self._frames.empty()

    def __enter__(self):
        if self._stream is None:
            self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def stop(self) -> None:
        """Make a running ``wait()`` return None (from another thread)."""
        self._stop.set()

    def _drain(self) -> None:
        if isinstance(self._stream, _FileStream):
            return  # recorded audio: nothing was captured "while away"
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                return

    def _next_frame(self) -> np.ndarray | None:
        while not self._stop.is_set():
            try:
                return self._frames.get(timeout=0.2)
            except queue.Empty:
                if self._stream is None:
                    raise RuntimeError("WakeListener.start() was not called")
                if isinstance(self._stream, _FileStream) and self._file_done.is_set():
                    return None  # end of the recorded audio
        return None

    # -- feedback ------------------------------------------------------------------------------

    def _tone(self, freq: float, seconds: float = 0.12) -> None:
        if not self.beep:
            return
        try:
            import sounddevice as sd

            rate = 22050
            t = np.arange(int(rate * seconds)) / rate
            env = np.minimum(1, np.minimum(t, seconds - t) / 0.01)  # 10 ms fade in/out
            sd.play((0.25 * np.sin(2 * np.pi * freq * t) * env).astype(np.float32), rate)
        except Exception:
            pass

    def _event(self, name: str, **info) -> None:
        try:
            self._on_event(name, info)
        except Exception:
            pass

    # -- main loop -----------------------------------------------------------------------------

    def wait(self, follow_up: float = 0.0) -> Utterance | None:
        """Block until someone talks to Jarvis; return what they said.

        With ``follow_up`` > 0, listen first for that many seconds *without* the wake word (right
        after Jarvis answered); return None if nobody speaks. Returns None too after ``stop()``.
        """
        self._stop.clear()
        self._drain()
        if follow_up > 0:
            audio = self._record(preroll=[], start_timeout=follow_up, follow_up=True)
            if audio is None:
                return None
            return self._transcribe(audio, wake_score=None)

        while not self._stop.is_set():
            hit = self._wait_for_wake()
            if hit is None:
                return None
            score, preroll = hit
            audio = self._record(preroll=preroll, start_timeout=self.start_timeout)
            if audio is None:
                continue  # woke up but nobody said anything: back to listening
            utt = self._transcribe(audio, wake_score=score)
            if utt is not None:
                return utt
        return None

    def _wait_for_wake(self) -> tuple[float, list[np.ndarray]] | None:
        self.detector.reset()
        recent = collections.deque(maxlen=max(1, int(round(config.PREROLL / config.FRAME_SECONDS))))
        self._event("listening")
        while True:
            frame = self._next_frame()
            if frame is None:
                return None
            score = self.detector.score(frame)
            recent.append(frame)
            if score >= self.threshold:
                self._event("wake", score=score)
                self._tone(880)
                self._warmup()
                return score, list(recent)

    def _warmup(self) -> None:
        if self.stt is None:
            return

        def run():
            try:
                self.stt.warmup()
            except Exception as e:  # the transcribe call will report it properly
                self._event("warmup_failed", error=str(e))

        threading.Thread(target=run, daemon=True).start()

    def _record(self, preroll: list[np.ndarray], start_timeout: float,
                follow_up: bool = False) -> np.ndarray | None:
        """Record until ``end_silence`` of silence after speech; None if speech never starts."""
        self.vad.reset()
        frames = list(preroll)
        for f in preroll:
            self.vad(f)
        waiting = collections.deque(maxlen=4)  # pre-roll while waiting in a follow-up window
        started = False
        speech_run = 0
        silence = 0.0
        elapsed = 0.0
        if not follow_up:
            self._event("recording")
        while True:
            frame = self._next_frame()
            if frame is None:
                return None
            elapsed += config.FRAME_SECONDS
            speech = self.vad(frame) >= self.vad_threshold
            if not started:
                if follow_up:
                    waiting.append(frame)
                else:
                    frames.append(frame)
                speech_run = speech_run + 1 if speech else 0
                # one frame is enough after the wake word; two in a follow-up window (clicks, echo)
                if speech_run >= (2 if follow_up else 1):
                    started = True
                    if follow_up:
                        frames.extend(waiting)
                        self._event("recording")
                elif elapsed >= start_timeout:
                    self._event("no_speech")
                    return None
                continue
            frames.append(frame)
            silence = 0.0 if speech else silence + config.FRAME_SECONDS
            if silence >= self.end_silence or elapsed >= self.max_utterance + (start_timeout if follow_up else 0):
                break
        self._tone(440)
        return np.concatenate(frames)

    def _transcribe(self, audio: np.ndarray, wake_score: float | None) -> Utterance | None:
        seconds = len(audio) / config.SAMPLE_RATE
        if self.stt is None:
            self._event("recorded", seconds=seconds)
            return Utterance("", "", None, seconds, wake_score)
        self._event("transcribing", seconds=seconds)
        started = time.monotonic()
        result = self.stt.transcribe(audio)
        raw = (result.get("text") or "").strip()
        text = strip_wake_words(raw)
        self._event("transcribed", text=text, seconds=time.monotonic() - started)
        if not text:
            self._event("empty")
            return None
        return Utterance(text, raw, result.get("language"), seconds, wake_score, result)
