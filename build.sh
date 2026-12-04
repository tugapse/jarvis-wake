#!/usr/bin/env bash
# Creates .venv and installs jarvis-wake into it (editable: a `git pull` needs no rebuild unless the
# dependencies change). Run ./run.sh afterwards, or link it as `jarvis-wake` on the PATH.
set -euo pipefail

RESET='\033[0m'
BOLD='\033[1m'
RED='\033[31m'
GREEN='\033[32m'
YELLOW='\033[33m'
BLUE='\033[34m'
CYAN='\033[36m'

show_help() {
  echo -e "${BOLD}${BLUE}jarvis-wake - Build${RESET}"
  echo -e "Creates .venv and installs jarvis-wake (openWakeWord models on onnxruntime) into it."
  echo -e ""
  echo -e "Usage: ${GREEN}./build.sh${RESET} [OPTIONS]"
  echo -e ""
  echo -e "${BOLD}Options:${RESET}"
  echo -e "  ${CYAN}--dev${RESET}        Also install pytest and build."
  echo -e "  ${CYAN}--clean${RESET}      Delete .venv first."
  echo -e "  ${CYAN}-h, --help${RESET}   Shows this help message and exits."
  echo -e ""
  echo -e "${BOLD}Environment Variables:${RESET}"
  echo -e "  ${YELLOW}PYTHON${RESET}       Interpreter for the venv (default: python3.13 if present, else python3)"
  echo -e ""
  echo -e "Needs a speech-to-text service: jarvis-stt (see README)."
}

DEV=0
CLEAN=0
while [[ "$#" -gt 0 ]]; do
  case $1 in
    --dev) DEV=1 ;;
    --clean) CLEAN=1 ;;
    -h|--help) show_help; exit 0 ;;
    *)
      echo -e "${RED}❌ Unknown parameter: $1${RESET}" >&2
      echo -e "Use ${CYAN}./build.sh --help${RESET} to see available options." >&2
      exit 1
      ;;
  esac
  shift
done

ROOT=$(dirname -- "$(realpath -- "$0")")
cd "$ROOT"

# onnxruntime wheels lag behind new Python releases: prefer 3.13.
PYTHON=${PYTHON:-$(command -v python3.13 || command -v python3 || true)}
if [ -z "$PYTHON" ]; then
  echo -e "${RED}❌ python3 is not installed.${RESET}" >&2
  exit 1
fi
if ! "$PYTHON" -m venv -h &> /dev/null; then
  echo -e "${RED}❌ The venv module is missing (Ubuntu: sudo apt install python3-venv).${RESET}" >&2
  exit 1
fi

TARGET="."
[ "$DEV" = 1 ] && TARGET=".[dev]"

if [ "$CLEAN" = 1 ] && [ -d .venv ]; then
  echo -e "${CYAN}○${RESET} Deleting .venv..."
  rm -rf .venv
fi
if [ ! -d .venv ]; then
  echo -e "${CYAN}○${RESET} Creating the virtual environment ($("$PYTHON" -V))..."
  "$PYTHON" -m venv .venv
fi

echo -e "${CYAN}○${RESET} Installing jarvis-wake${TARGET#.}..."
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e "$TARGET"
if ! .venv/bin/python -c "import sounddevice" &> /dev/null; then
  echo -e "  ${YELLOW}sounddevice can't load PortAudio: install it (Ubuntu: libportaudio2, Arch: portaudio).${RESET}"
fi

echo -e "${GREEN}✔${RESET} Built: jarvis-wake $(.venv/bin/jarvis-wake --version)"
echo ""
echo "======================================================"
echo "Run it with ./run.sh (same arguments as jarvis-wake), e.g.:"
echo "  ./run.sh download    # the wake word and VAD models (also fetched on first use)"
echo "  ./run.sh test        # live scores from the microphone"
echo "  ./run.sh listen      # wake word → record → transcribe with jarvis-stt"
echo "======================================================"
