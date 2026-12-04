"""jarvis-wake command line.

W0 commands, to decide whether the pretrained "hey jarvis" model is good enough:

    jarvis-wake listen             wake word → record → transcribe with jarvis-stt, print the text
    jarvis-wake test               live scores from the microphone, detections, CPU use
    jarvis-wake score FILE.wav...  offline scores of recorded files
    jarvis-wake download           fetch the models
"""

import argparse
import collections
import json
import os
import shlex
import subprocess
import queue
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from jarvis_wake import __version__, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jarvis-wake", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--model", default=config.DEFAULT_MODEL,
                        help=f"wake model name or .onnx path (default {config.DEFAULT_MODEL})")
    parser.add_argument("--models-dir", type=Path, default=None,
                        help="model folder (default $JARVIS_WAKE_MODELS or the user data folder)")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("test", help="live scores from the microphone")
    t.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    t.add_argument("--cooldown", type=float, default=config.DEFAULT_COOLDOWN,
                   help="seconds to ignore new detections after one")
    t.add_argument("--device", default=None, help="input device index or name (sounddevice)")
    t.add_argument("--clips", type=Path, default=None,
                   help="save ~3 s of audio around each detection here (to check false triggers)")
    t.add_argument("--log", type=Path, default=None, help="append detections to this file")
    t.add_argument("--minutes", type=float, default=0, help="stop after this long (0 = Ctrl+C)")

    s = sub.add_parser("score", help="scores of recorded wav files")
    s.add_argument("files", nargs="+", type=Path)
    s.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    s.add_argument("--cooldown", type=float, default=config.DEFAULT_COOLDOWN)
    s.add_argument("--timeline", action="store_true", help="print every frame above 0.05")

    sub.add_parser("download", help="download the models")

    l = sub.add_parser("listen", help="wake word → record → transcribe with jarvis-stt")
    l.add_argument("--url", default=os.environ.get("VOICE_INPUT_URL", config.STT_URL),
                   help=f"jarvis-stt address (default $VOICE_INPUT_URL or {config.STT_URL})")
    l.add_argument("--token", default=os.environ.get("VOICE_INPUT_TOKEN"),
                   help="Bearer token when jarvis-stt runs with --token (default $VOICE_INPUT_TOKEN)")
    l.add_argument("--language", default=config.STT_LANGUAGE, help="pt, en, … or auto (default pt)")
    l.add_argument("--prompt", default=config.STT_PROMPT, help="Whisper initial prompt ('' for none)")
    l.add_argument("--threshold", type=float, default=config.DEFAULT_THRESHOLD)
    l.add_argument("--device", default=None, help="input device index or name (sounddevice)")
    l.add_argument("--no-beep", action="store_true", help="no sound on wake and at the end")
    l.add_argument("--follow-up", type=float, default=0,
                   help="after each text, listen this many seconds without the wake word")
    l.add_argument("--once", action="store_true", help="exit after the first text")
    l.add_argument("--json", action="store_true", help="one JSON object per text on stdout")
    l.add_argument("--exec", dest="exec_cmd", default=None,
                   help="run this command with the text as its last argument")
    l.add_argument("--file", type=Path, default=None,
                   help="read a wav instead of the microphone (testing)")
    l.add_argument("--no-wake", action="store_true",
                   help="skip the wake word: treat the start as a follow-up window (testing)")

    args = parser.parse_args(argv)
    if args.command == "download":
        from jarvis_wake.models import ensure_models
        for path in ensure_models(args.model, args.models_dir).values():
            print(path)
        return 0
    if args.command == "score":
        return cmd_score(args)
    if args.command == "listen":
        return cmd_listen(args)
    return cmd_test(args)


# ---------------------------------------------------------------------------------------------
# score


def load_wav(path: Path) -> np.ndarray:
    """Read a wav as 16 kHz mono int16 (linear resampling is enough for scoring)."""
    with wave.open(str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    elif width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 65536
    elif width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) * 256
    else:
        raise ValueError(f"{path}: unsupported sample width {width}")
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != config.SAMPLE_RATE:
        n = int(len(audio) * config.SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return np.clip(audio, -32768, 32767).astype(np.int16)


def cmd_score(args) -> int:
    from jarvis_wake.detector import WakeDetector

    detector = WakeDetector(args.model, args.models_dir)
    print(f"{'file':40} {'max':>6} {'at':>7} {'hits':>5}")
    for path in args.files:
        audio = load_wav(path)
        # one second of silence first and last, so the model's window fills and drains
        pad = np.zeros(config.SAMPLE_RATE, dtype=np.int16)
        audio = np.concatenate([pad, audio, pad])
        detector.reset()
        best, best_at, hits, last_hit = 0.0, 0.0, 0, -1e9
        for i in range(0, len(audio) - config.FRAME_SAMPLES + 1, config.FRAME_SAMPLES):
            t = i / config.SAMPLE_RATE - 1.0
            score = detector.score(audio[i:i + config.FRAME_SAMPLES])
            if args.timeline and score >= 0.05:
                print(f"    {t:7.2f}s {score:.3f}")
            if score > best:
                best, best_at = score, t
            if score >= args.threshold and t - last_hit >= args.cooldown:
                hits, last_hit = hits + 1, t
        print(f"{str(path)[-40:]:40} {best:6.3f} {best_at:6.2f}s {hits:5d}")
    return 0


# ---------------------------------------------------------------------------------------------
# listen


_EVENT_TEXT = {
    "listening": "listening for \"hey jarvis\"…",
    "recording": "recording…",
    "no_speech": "nothing said, back to listening",
    "empty": "empty transcript, back to listening",
}


def cmd_listen(args) -> int:
    from jarvis_wake.listener import WakeListener
    from jarvis_wake.stt import SttClient, SttError

    stt = SttClient(args.url, args.language, args.token, prompt=args.prompt)
    try:
        health = stt.health()
    except SttError as e:
        print(e, file=sys.stderr)
        return 2

    def on_event(name, info):
        if name == "wake":
            msg = f"wake ({info['score']:.2f})"
        elif name == "transcribing":
            msg = f"transcribing {info['seconds']:.1f}s of audio…"
        elif name == "warmup_failed":
            msg = f"warmup failed: {info['error']}"
        else:
            msg = _EVENT_TEXT.get(name)
        if msg:
            print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)

    print(f"jarvis-stt {health.get('version', '?')} at {args.url}, device {health.get('device', '?')}",
          file=sys.stderr)
    listener = WakeListener(stt=stt, model=args.model, threshold=args.threshold, device=args.device,
                            beep=not args.no_beep and args.file is None, models_dir=args.models_dir,
                            on_event=on_event)
    if args.file:
        listener.start_audio(load_wav(args.file))
    else:
        listener.start()
    follow_up = 8.0 if args.no_wake else 0.0
    try:
        while True:
            try:
                utt = listener.wait(follow_up=follow_up)
            except SttError as e:
                print(e, file=sys.stderr)
                if args.file or args.once:
                    return 2
                continue
            if utt is None:
                if args.file:  # recorded audio ran out
                    return 0
                follow_up = 0.0
                continue
            if args.json:
                print(json.dumps({"text": utt.text, "raw_text": utt.raw_text, "language": utt.language,
                                  "audio_seconds": round(utt.audio_seconds, 2),
                                  "wake_score": utt.wake_score, "stt": utt.stt}, ensure_ascii=False),
                      flush=True)
            else:
                print(utt.text, flush=True)
            if args.exec_cmd:
                subprocess.run(shlex.split(args.exec_cmd) + [utt.text])
            if args.once:
                return 0
            follow_up = args.follow_up
    except KeyboardInterrupt:
        return 0
    finally:
        listener.close()


# ---------------------------------------------------------------------------------------------
# test (live)


def _bar(score: float, width: int = 20) -> str:
    n = int(round(min(max(score, 0.0), 1.0) * width))
    return "█" * n + "·" * (width - n)


def _save_clip(directory: Path, frames: list[np.ndarray], stamp: str, score: float) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stamp}_{score:.2f}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(config.SAMPLE_RATE)
        w.writeframes(np.concatenate(frames).tobytes())
    return path


def cmd_test(args) -> int:
    import sounddevice as sd

    from jarvis_wake.detector import WakeDetector

    detector = WakeDetector(args.model, args.models_dir)
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    frames: "queue.Queue[np.ndarray]" = queue.Queue()

    def on_audio(indata, _frames, _time, status):
        if status:
            print(f"\n[audio] {status}", file=sys.stderr)
        frames.put(indata[:, 0].copy())

    before = collections.deque(maxlen=int(2.5 / config.FRAME_SECONDS))
    after_frames = int(0.5 / config.FRAME_SECONDS)
    pending: list | None = None  # [frames, stamp, score, frames still to collect]
    recent = collections.deque(maxlen=int(10 / config.FRAME_SECONDS))
    scores: list[float] = []
    detections: list[tuple[str, float]] = []
    last_hit = -1e9
    log = open(args.log, "a", encoding="utf-8") if args.log else None

    print(f"model {detector.name}, threshold {args.threshold}, cooldown {args.cooldown}s. "
          f"Say \"hey jarvis\". Ctrl+C to stop.")
    start_wall, start_cpu = time.monotonic(), time.process_time()
    try:
        with sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="int16",
                            blocksize=config.FRAME_SAMPLES, device=device, callback=on_audio):
            while True:
                frame = frames.get()
                now = time.monotonic() - start_wall
                score = detector.score(frame)
                scores.append(score)
                recent.append(score)
                before.append(frame)

                if pending is not None:
                    pending[0].append(frame)
                    pending[3] -= 1
                    if pending[3] <= 0:
                        path = _save_clip(args.clips, pending[0], pending[1], pending[2])
                        print(f"\n    clip {path}")
                        pending = None

                if score >= args.threshold and now - last_hit >= args.cooldown:
                    last_hit = now
                    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                    detections.append((stamp, score))
                    print(f"\n>>> DETECTED {stamp}  score {score:.3f}  (#{len(detections)})")
                    if log:
                        log.write(f"{datetime.now().isoformat(timespec='seconds')}\t{score:.3f}\n")
                        log.flush()
                    if args.clips and pending is None:
                        pending = [list(before), stamp, score, after_frames]

                if len(scores) % 3 == 0:  # ~4 updates per second
                    cpu = 100 * (time.process_time() - start_cpu) / max(now, 1e-6)
                    lag = frames.qsize()
                    print(f"\r{int(now) // 60:3d}:{int(now) % 60:02d}  {score:5.3f} {_bar(score)}"
                          f"  peak10s {max(recent):5.3f}  hits {len(detections)}"
                          f"  cpu {cpu:4.1f}%" + (f"  lag {lag}" if lag > 2 else "") + "   ",
                          end="", flush=True)

                if args.minutes and now >= args.minutes * 60:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if log:
            log.close()

    elapsed = time.monotonic() - start_wall
    cpu = 100 * (time.process_time() - start_cpu) / max(elapsed, 1e-6)
    print("\n\n--- summary ---")
    print(f"duration      {elapsed / 60:.1f} min")
    print(f"detections    {len(detections)}  ({len(detections) / max(elapsed / 3600, 1e-9):.1f}/hour)")
    if scores:
        arr = np.array(scores)
        print(f"score p50/p99/max  {np.percentile(arr, 50):.3f} / {np.percentile(arr, 99):.3f} / {arr.max():.3f}")
    print(f"cpu (one core) {cpu:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
