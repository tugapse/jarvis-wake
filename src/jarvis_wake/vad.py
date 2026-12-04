"""Silero VAD (v4 ONNX) for the end of an utterance."""

from pathlib import Path

import numpy as np

from jarvis_wake.detector import onnx_session


class SileroVAD:
    """Speech probability per 80 ms frame (scored in two 40 ms halves, like openWakeWord)."""

    CHUNK = 640

    def __init__(self, path: Path):
        self._model = onnx_session(path)
        self._sr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        probs = []
        for i in range(0, len(frame), self.CHUNK):
            chunk = (frame[i:i + self.CHUNK] / 32767).astype(np.float32)[None, :]
            out, self._h, self._c = self._model.run(
                None, {"input": chunk, "h": self._h, "c": self._c, "sr": self._sr})
            probs.append(float(out[0][0]))
        return float(np.mean(probs))
