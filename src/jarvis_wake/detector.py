"""Score audio frames for the wake word.

This runs openWakeWord's three ONNX models directly: melspectrogram → speech embedding → wake word
classifier. The streaming logic follows openWakeWord (https://github.com/dscripka/openWakeWord,
Apache-2.0) for 80 ms frames. We don't depend on the `openwakeword` package because on Linux it
requires `tflite-runtime`, which has no wheels for Python 3.12+.
"""

from pathlib import Path

import numpy as np

from jarvis_wake import config
from jarvis_wake.models import ensure_models

MEL_BINS = 32
EMBEDDING_WINDOW = 76  # melspectrogram frames per embedding
EMBEDDING_DIM = 96
MEL_CONTEXT = 160 * 3  # extra samples so the melspectrogram of one frame has full windows
WARMUP_FRAMES = 5  # openWakeWord returns 0 for the first frames after a reset


def onnx_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class WakeDetector:
    """Streaming wake word scores for 80 ms frames (1280 int16 samples at 16 kHz)."""

    def __init__(self, model: str = config.DEFAULT_MODEL, directory: Path | None = None):
        paths = ensure_models(model, directory)
        self.name = paths["wake"].stem
        self._mel = onnx_session(paths["melspec"])
        self._emb = onnx_session(paths["embedding"])
        self._wake = onnx_session(paths["wake"])
        wake_input = self._wake.get_inputs()[0]
        self._wake_input = wake_input.name
        self._n_features = int(wake_input.shape[1])  # 16 embeddings ≈ 1.3 s
        self.reset()

    # -- pipeline ------------------------------------------------------------------------------

    def _melspectrogram(self, audio: np.ndarray) -> np.ndarray:
        out = self._mel.run(None, {"input": audio.astype(np.float32)[None, :]})[0]
        return np.squeeze(out) / 10 + 2  # the transform openWakeWord applies

    def _embeddings(self, windows: np.ndarray) -> np.ndarray:
        out = self._emb.run(None, {"input_1": windows.astype(np.float32)[..., None]})[0]
        return out.reshape(-1, EMBEDDING_DIM)

    def reset(self) -> None:
        """Forget the audio history (after a detection, or when listening starts again)."""
        self._raw = np.zeros(0, dtype=np.int16)
        self._melbuf = np.ones((EMBEDDING_WINDOW, MEL_BINS), dtype=np.float32)
        # openWakeWord fills the feature history with embeddings of 4 s of noise
        noise = np.random.default_rng(0).integers(-1000, 1000, 16000 * 4).astype(np.int16)
        spec = self._melspectrogram(noise)
        windows = np.array([spec[i:i + EMBEDDING_WINDOW]
                            for i in range(0, spec.shape[0] - EMBEDDING_WINDOW + 1, 8)])
        self._features = self._embeddings(windows)[-self._n_features:]
        self._frames = 0

    def score(self, frame: np.ndarray) -> float:
        """Score one 80 ms frame; returns 0..1."""
        if frame.dtype != np.int16:
            raise ValueError("frame must be int16")
        if frame.shape != (config.FRAME_SAMPLES,):
            raise ValueError(f"frame must have {config.FRAME_SAMPLES} samples")

        self._raw = np.concatenate([self._raw, frame])[-(config.FRAME_SAMPLES + MEL_CONTEXT):]
        # (right after a reset there is no context yet; openWakeWord also uses what it has)
        self._melbuf = np.vstack([self._melbuf, self._melspectrogram(self._raw)])[-EMBEDDING_WINDOW:]
        embedding = self._embeddings(self._melbuf[None, :, :])
        self._features = np.vstack([self._features, embedding])[-self._n_features:]

        out = self._wake.run(None, {self._wake_input: self._features[None, :, :].astype(np.float32)})[0]
        self._frames += 1
        if self._frames <= WARMUP_FRAMES:
            return 0.0
        return float(np.squeeze(out))
