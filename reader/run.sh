#!/usr/bin/env bash
# Install and run the reader on this machine.
#
#   bash reader/run.sh install     # once: a venv with the pipeline's deps
#   bash reader/run.sh start       # start it in the background on $PORT
#   bash reader/run.sh stop
#   bash reader/run.sh logs [n]
#
# The provider comes from the environment: GEMINI_API_KEY and friends are the
# same variables the chapter pipeline uses, so nothing here knows about models.
set -euo pipefail

APP_DIR="${APP_DIR:-/data/home/mab}"
VENV="${VENV:-/data/home/reader-venv}"
PYVER="${PYVER:-3.12}"          # the pipeline's own runtime: rapidocr has no 3.13 build
PORT="${PORT:-8080}"
LOG="${LOG:-/data/home/reader.log}"
PIDF="${PIDF:-/data/home/reader.pid}"
ENVF="${ENVF:-/data/home/reader.env}"

case "${1:-start}" in
  install)
    command -v tesseract >/dev/null || { echo "tesseract missing"; exit 1; }
    if command -v uv >/dev/null; then
      uv venv --python "$PYVER" "$VENV"
      uv pip install --python "$VENV/bin/python" -r "$APP_DIR/requirements.txt" -r "$APP_DIR/reader/requirements.txt"
    else
      [ -d "$VENV" ] || python3 -m venv "$VENV"
      "$VENV/bin/pip" install --quiet --upgrade pip
      "$VENV/bin/pip" install --quiet -r "$APP_DIR/requirements.txt" -r "$APP_DIR/reader/requirements.txt"
    fi
    echo "installed into $VENV"
    ;;
  start)
    cd "$APP_DIR"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      echo "already running: pid $(cat "$PIDF")"; exit 0
    fi
    set -a; [ -f "$ENVF" ] && . "$ENVF"; set +a
    PAGE_FAST=1 nohup "$VENV/bin/python" -m reader.server --port "$PORT" >>"$LOG" 2>&1 &
    echo $! > "$PIDF"
    sleep 4
    echo "started pid $(cat "$PIDF") on port $PORT"
    ;;
  stop)
    if [ -f "$PIDF" ]; then kill "$(cat "$PIDF")" 2>/dev/null || true; fi
    rm -f "$PIDF"
    echo "stopped"
    ;;
  logs)
    tail -n "${2:-40}" "$LOG"
    ;;
  *)
    echo "usage: $0 {install|start|stop|logs}"; exit 2;;
esac
