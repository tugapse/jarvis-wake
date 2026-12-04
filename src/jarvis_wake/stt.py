"""Client for the jarvis-stt daemon (`jarvis-stt serve`). Standard library only."""

import io
import json
import urllib.error
import urllib.parse
import urllib.request
import wave

import numpy as np

from jarvis_wake import config


class SttError(RuntimeError):
    """The STT service answered with an error."""


class SttUnavailable(SttError):
    """The STT service can't be reached."""

    def __init__(self, url: str, reason: str):
        super().__init__(
            f"The speech-to-text service at {url} isn't answering ({reason}). "
            f"Start it with `jarvis-stt serve` (or `systemctl --user start jarvis-stt`), "
            f"or point VOICE_INPUT_URL at the right address.")


def wav_bytes(audio: np.ndarray, rate: int = config.SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.astype(np.int16).tobytes())
    return buf.getvalue()


class SttClient:
    def __init__(self, url: str = config.STT_URL, language: str = config.STT_LANGUAGE,
                 token: str | None = None, timeout: float = config.STT_TIMEOUT,
                 prompt: str | None = config.STT_PROMPT):
        self.url = url.rstrip("/")
        self.prompt = prompt or None  # Whisper initial_prompt: keep it short (names, a sample phrase)
        self.language = language or "auto"
        self.token = token or None
        self.timeout = timeout

    def _request(self, method: str, path: str, body: bytes | None = None,
                 content_type: str | None = None, timeout: float | None = None) -> dict:
        req = urllib.request.Request(self.url + path, data=body, method=method)
        if content_type:
            req.add_header("Content-Type", content_type)
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                message = json.loads(e.read()).get("error") or e.reason
            except Exception:
                message = e.reason
            raise SttError(f"{method} {path}: HTTP {e.code}: {message}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise SttUnavailable(self.url, str(reason)) from None

    def _query(self, language: str | None, prompt: str | None = None) -> str:
        params = {"language": language or self.language}
        if prompt:
            params["prompt"] = prompt[:500]
        return "?" + urllib.parse.urlencode(params)

    def health(self) -> dict:
        return self._request("GET", "/health", timeout=5)

    def warmup(self, language: str | None = None) -> dict:
        return self._request("POST", "/warmup" + self._query(language), body=b"", timeout=5)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> dict:
        """Send 16 kHz int16 audio; returns the daemon's JSON (``text``, ``language``, timings…)."""
        return self._request("POST", "/transcribe" + self._query(language, self.prompt), body=wav_bytes(audio),
                             content_type="audio/wav")
