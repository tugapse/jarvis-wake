# jarvis-wake

"hey jarvis" wake word for Jarvis (`~/Code/ai`). Its own pip package (`jarvis-wake`), published on
the user's index https://tugapse.github.io/python-index/ like `jarvis-stt`. Jarvis uses it as an
optional module installed by `ai install` (an engine `voice_input` that installs jarvis-stt +
jarvis-wake). Chat with the user in Portuguese (PT-PT); code, docs and commits in English.

The plan, the phases (W0–W5) and every decision live in the Project Hub ticket
"Wake word \"hey jarvis\" (módulo jarvis-wake)" on the "Jarvis Ai" board (id 1796393290367).
Record new decisions there.

## Shape

- Mic always open (sounddevice, 16 kHz mono int16, 80 ms frames) → openWakeWord score → threshold
  + cooldown → beep → record until 1 s of silence (Silero VAD, max 20 s) → `POST /transcribe` to the
  jarvis-stt daemon (URL, never an import) → text to Jarvis. Detection pauses while Jarvis speaks.
- No transcription here, no CUDA. Dependencies stay light: onnxruntime, sounddevice, numpy.
- `POST /warmup` to jarvis-stt the moment the wake word fires, so the model load overlaps the speech.

## jarvis-stt daemon contract (built by the jarvis-stt session, 2026-12-04, develop, not published)

- Start: `jarvis-stt serve` (systemd user unit in jarvis-stt `contrib/jarvis-stt.service`).
  Default URL `http://127.0.0.1:8178` → default of `VOICE_INPUT_URL`.
- `POST /transcribe?language=auto|pt|en`, raw audio body (16 kHz mono int16 WAV is the fast path).
  200 → `{text, language, language_probability, duration, model, device, queue_ms, load_ms,
  detect_ms, transcribe_ms}`. Errors `{"error"}`: 400, 401, 404, 405, 413, 415, 500, 503.
- `POST /warmup[?language=]` → 202 `{status: loading|loaded, models}`, loads in the background.
  `POST /unload` exists too.
- `GET /health` (never needs the token) → `{status, version, loaded, models, devices, busy, queued,
  loading, device, compute_type, idle_unload_s}`.
- One request at a time, queued, never refused. LAN: `--host 0.0.0.0 --token X` → we send
  `Authorization: Bearer X`.
- Timing on the user's PC (LLM holding ~2.3 GB): cold warmup with `auto` ~4.2 s (both models),
  only the PT model ~2.4 s; warm transcription well under 1 s for 20 s of audio; CPU fallback
  20 s of speech ~8–15 s. Idle unload after 10 min.
- Our choices from this: client timeout 60 s; default `language=pt` (skips detection and needs one
  model), configurable; call `/warmup?language=<same>` on wake; check `/health` at startup for the
  "not running, start it with `jarvis-stt serve`" error.

## Status

- 2026-12-04: W0–W3 + docs done in one go (the user asked to go to the end and test at the end).
  Git: master + develop (git-flow), initial commit 2026-12-04. No GitHub remote yet; the user creates tugapse/jarvis-wake and pushes.
- `src/jarvis_wake/`: `config.py` (defaults), `models.py` (download on first use; models are
  CC BY-NC-SA, never in the wheel), `detector.py` (`WakeDetector`: our own ONNX pipeline
  melspectrogram → embedding → wake model; scores match openWakeWord within 3e-4), `vad.py`
  (Silero v4), `stt.py` (`SttClient`, stdlib urllib; `SttUnavailable` says how to start
  jarvis-stt), `listener.py` (`WakeListener.wait(follow_up=…)` → `Utterance`; drains audio captured
  between calls, so no self-wake while the caller speaks; `start_audio()` for tests), `cli.py`
  (`listen`, `test`, `score`, `download`).
- Findings: `openwakeword` 0.6.0 needs `tflite-runtime` on Linux (no wheels for py ≥ 3.12), so we
  don't depend on it. Measured ~7% of one core listening. With Piper TTS voices: English
  "Hey Jarvis" scores 0.99, the PT-PT voice saying "Hey Jarvis" scores ~0 (Portuguese "j"). So the
  pretrained model wants the English pronunciation; a custom PT model may be needed (user's live
  test decides).
- `tests/data/hey_jarvis_then_pt.wav`: Piper voices (en_US lessac + pt_PT tugão) — "O Jarvis
  disse…" (must not wake), "Hey Jarvis.", "Qual é a previsão do tempo para Lisboa amanhã?".
- The Jarvis side lives in `~/Code/ai` (branch feature/voice-wake): `ai voice`
  (`src/ai/cli/voice.py`, `src/ai/modules/voice/voice_input.py`), engine `voice_input` in
  `scripts/install_engines.py`, config keys VOICE_INPUT_* / WAKE_*.
- Publishing: `.github/workflows/publish_to_pypi_pages.yml` (copied from jarvis-stt; every push to
  master; needs the `GH_PAT_INDEX_REPO` secret and a GitHub repo tugapse/jarvis-wake).

## Run

```bash
.venv/bin/pip install -e ".[dev]" && .venv/bin/jarvis-wake download
.venv/bin/pytest -q
# end to end with a dev jarvis-stt (the other project) on 8179, not the default 8178:
~/Code/jarvis-stt/.venv/bin/jarvis-stt serve --port 8179 --idle-unload 120 &
.venv/bin/jarvis-wake listen --url http://127.0.0.1:8179 --file tests/data/hey_jarvis_then_pt.wav
```
