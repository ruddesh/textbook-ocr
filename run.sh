#!/usr/bin/env bash
# Vocab Importer — start / stop / restart / status / logs
# Usage: ./run.sh [start|stop|restart|status|logs]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PID_FILE="$SCRIPT_DIR/.server.pid"
LOG_FILE="$SCRIPT_DIR/.server.log"
PORT="${PORT:-7777}"

green()  { printf "\033[32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[33m%s\033[0m\n" "$*"; }
red()    { printf "\033[31m%s\033[0m\n" "$*"; }

_venv_python() {
  if [ ! -f "$SCRIPT_DIR/.venv/bin/python" ]; then
    red "Virtualenv not found. Run ./setup.sh first."
    exit 1
  fi
  echo "$SCRIPT_DIR/.venv/bin/python"
}

_is_server_running() {
  [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null
}

cmd_start() {
  if _is_server_running; then
    yellow "Server is already running (PID $(cat "$PID_FILE")). Use './run.sh stop' first."
    exit 0
  fi

  local python
  python=$(_venv_python)

  green "▶ Starting Vocab Importer on port ${PORT}…"
  nohup "$python" "$SCRIPT_DIR/importer.py" \
    >"$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"

  sleep 1
  if ! _is_server_running; then
    red "Server failed to start. Check logs:"
    tail -20 "$LOG_FILE"
    rm -f "$PID_FILE"
    exit 1
  fi

  green "✅ Server running (PID $(cat "$PID_FILE"))"
  green "   Open: http://localhost:${PORT}"
  green "   Logs: ./run.sh logs"
  green "   Stop: ./run.sh stop"
}

cmd_stop() {
  if ! _is_server_running; then
    yellow "Server is not running."
    rm -f "$PID_FILE"
    exit 0
  fi

  local pid
  pid=$(cat "$PID_FILE")
  green "▶ Stopping server (PID $pid)…"
  kill "$pid"

  local i=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 1; i=$((i+1))
    if [ "$i" -ge 5 ]; then
      yellow "  Process did not exit cleanly — sending SIGKILL."
      kill -9 "$pid" 2>/dev/null || true
      break
    fi
  done

  rm -f "$PID_FILE"
  green "✅ Server stopped."
}

cmd_status() {
  if _is_server_running; then
    green "● Server is running (PID $(cat "$PID_FILE")) on port ${PORT}"
  else
    yellow "○ Server is not running."
    rm -f "$PID_FILE" 2>/dev/null || true
  fi
}

cmd_logs() {
  if [ ! -f "$LOG_FILE" ]; then
    yellow "No log file found. Has the server been started yet?"
    exit 0
  fi
  tail -f "$LOG_FILE"
}

cmd_restart() {
  cmd_stop
  sleep 1
  cmd_start
}

case "${1:-help}" in
  start)   cmd_start   ;;
  stop)    cmd_stop    ;;
  restart) cmd_restart ;;
  status)  cmd_status  ;;
  logs)    cmd_logs    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs}"
    exit 1
    ;;
esac
