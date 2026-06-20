#!/usr/bin/env bash
# Vocab Importer — one-shot setup for macOS + Apple Silicon.
# Idempotent: safe to re-run.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

green()  { printf "\033[32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[33m%s\033[0m\n" "$*"; }
red()    { printf "\033[31m%s\033[0m\n" "$*"; }

# -- 1. Homebrew & system deps -------------------------------------------------
if ! command -v brew >/dev/null 2>&1; then
  red "Homebrew not found. Install it first: https://brew.sh"
  exit 1
fi

green "▶ Checking system dependencies…"
for pkg in python@3.11 ollama; do
  if brew list --formula "$pkg" &>/dev/null; then
    green "  $pkg already installed — skipping."
  else
    brew install "$pkg"
  fi
done

# -- 2. Python version check ---------------------------------------------------
PYTHON=""
for candidate in python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  red "python3.11 not found on PATH. Did 'brew install python@3.11' succeed?"
  exit 1
fi
green "  Using Python: $($PYTHON --version)"

# -- 3. Python venv + packages -------------------------------------------------
if [ ! -d ".venv" ]; then
  green "▶ Creating Python virtualenv at .venv…"
  "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip wheel --quiet
green "▶ Installing Python packages (PaddleOCR may take a few minutes)…"
pip install -r requirements.txt

# -- 4. Optional: pull qwen2-vl for vision fallback mode ----------------------
yellow ""
yellow "Optional: pull qwen2.5vl:7b for vision fallback mode (~6GB)."
yellow "This is only needed for messy/angled photos. Skip if you only have clean scans."
yellow ""
read -r -p "Pull qwen2-vl now? [y/N] " PULL_VISION
if [[ "${PULL_VISION:-n}" =~ ^[Yy]$ ]]; then
  # Start Ollama temporarily if not running
  OLLAMA_STARTED=0
  if ! pgrep -qx ollama; then
    yellow "▶ Starting Ollama temporarily…"
    nohup ollama serve >/tmp/ollama.log 2>&1 &
    OLLAMA_STARTED=1
    i=0
    until ollama list >/dev/null 2>&1; do
      sleep 1; i=$((i+1))
      if [ "$i" -ge 15 ]; then
        red "Ollama failed to start within 15s. Check /tmp/ollama.log"; exit 1
      fi
    done
  fi

  if ollama list 2>/dev/null | grep -q "qwen2.5vl"; then
    green "  qwen2.5vl already downloaded — skipping."
  else
    green "▶ Pulling qwen2.5vl:7b (~6GB)…"
    ollama pull qwen2.5vl:7b
  fi

  if [ "$OLLAMA_STARTED" -eq 1 ]; then
    pkill -x ollama 2>/dev/null || true
  fi
else
  yellow "  Skipped. You can pull it later with: ollama pull qwen2.5vl:7b"
fi

# -- 5. Make scripts executable ------------------------------------------------
chmod +x "$SCRIPT_DIR/run.sh"

green ""
green "✅ Setup complete."
green "   Start the server:  ./run.sh start"
green "   Stop the server:   ./run.sh stop"
green "   View logs:         ./run.sh logs"
green "   Open:              http://localhost:7777"
