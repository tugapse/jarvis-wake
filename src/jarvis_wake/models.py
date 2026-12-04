"""Download the ONNX models on first use."""

import urllib.request
from pathlib import Path

from jarvis_wake import config


def model_path(name: str, directory: Path | None = None) -> Path:
    """Path of a model by name (``hey_jarvis_v0.1``) or file name; a path is returned as is."""
    p = Path(name)
    if p.suffix == ".onnx" and (p.is_absolute() or p.exists()):
        return p
    directory = directory or config.models_dir()
    return directory / (name if name.endswith(".onnx") else f"{name}.onnx")


def ensure_models(wake_model: str, directory: Path | None = None, vad: bool = False) -> dict[str, Path]:
    """Make sure the feature models and the wake model (and the VAD) exist; download what is missing."""
    directory = directory or config.models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    wanted = [("melspec", config.FEATURE_MODELS[0]), ("embedding", config.FEATURE_MODELS[1]),
              ("wake", wake_model)]
    if vad:
        wanted.append(("vad", config.VAD_MODEL))
    for key, name in wanted:
        path = model_path(name, directory)
        if not path.exists():
            if path.parent != directory:
                raise FileNotFoundError(path)
            _download(config.MODELS_URL + path.name, path)
        paths[key] = path
    return paths


def _download(url: str, target: Path) -> None:
    print(f"Downloading {url}")
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1 << 16):
            out.write(chunk)
    tmp.replace(target)
