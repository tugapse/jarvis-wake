# jarvis-wake

"Hey jarvis" for [Jarvis](https://github.com/tugapse/ai). It listens to the microphone for the wake
word, records what you say next until you stop talking, and hands the audio to a
[jarvis-stt](https://github.com/tugapse/jarvis-stt) service for the text. A pet project.

- Wake word: the pretrained openWakeWord `hey_jarvis` model, run directly with onnxruntime on the
  CPU (~7% of one core while listening).
- End of speech: Silero VAD. Recording stops after 1 s of silence, or at 20 s.
- No Whisper, no CUDA here. Dependencies: onnxruntime, sounddevice, numpy.

Jarvis uses it for `ai voice` (installed by `ai install` → *Voice Input*). It works on its own too.

## Install

```bash
pip install --extra-index-url https://tugapse.github.io/python-index/ jarvis-wake
# and a speech-to-text service, on this machine or another:
pipx install --pip-args="--extra-index-url https://tugapse.github.io/python-index/" "jarvis-stt[cuda]"
jarvis-stt service install     # Linux; elsewhere run `jarvis-stt serve`
```

Or from a checkout, with the scripts (a `.venv` in the folder):

```bash
./build.sh            # --dev, --clean; --help
./run.sh test         # run.sh = jarvis-wake with the same arguments, also through a symlink
```

On Linux, sounddevice needs PortAudio (`libportaudio2` on Debian/Ubuntu, `portaudio` on Arch).

## Use

```bash
jarvis-wake listen                       # print what you say after each "hey jarvis"
jarvis-wake listen --follow-up 8         # after each text, 8 s to go on without the wake word
jarvis-wake listen --exec notify-send    # run a command with the text as its last argument
jarvis-wake listen --json --once         # one JSON object, then exit
jarvis-wake test                         # live wake word scores, detections, CPU use
jarvis-wake test --minutes 60 --clips clips --log wake.log   # count false wake-ups for an hour
jarvis-wake score recording.wav          # scores of a recording
```

`listen` talks to `http://127.0.0.1:8178` (`--url` or `$VOICE_INPUT_URL`), in Portuguese
(`--language`, or `auto`). It calls the service's `/warmup` the moment it wakes, so the model
loads while you're still talking.

From Python:

```python
from jarvis_wake.listener import WakeListener
from jarvis_wake.stt import SttClient

with WakeListener(stt=SttClient("http://127.0.0.1:8178")) as listener:
    while True:
        utt = listener.wait()          # blocks until "hey jarvis" + something said
        print(utt.text)
```

`wait()` only looks at the microphone while it runs: whatever was captured in between (your
program speaking its answer, say) is thrown away, so it can't wake itself up.

## Saying it

The model was trained on English speech. "Hey jarvis" the English way ("hey DJAR-vis") wakes it
reliably. A Portuguese "Jarvis" (with the *j* of *já*) often doesn't. If that's your case, try a
lower `--threshold`, or train your own model (openWakeWord's training notebook).

## Models and licence

The code is ours. The streaming feature pipeline follows openWakeWord (Apache-2.0). The pretrained
models (`hey_jarvis_v0.1`, the melspectrogram and embedding models) are CC BY-NC-SA 4.0, so they
are downloaded on first use to `~/.local/share/jarvis-wake/models` (`$JARVIS_WAKE_MODELS`) and
never shipped in the package: personal, non-commercial use. Silero VAD is MIT.

## Development

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/jarvis-wake download && .venv/bin/pytest -q
```

Every push to `master` publishes to the index (bump the version in `pyproject.toml` first).
