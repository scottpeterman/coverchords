#!/usr/bin/env bash
# Runs the web page and the worker together, on the CPU. Ctrl+C stops both.
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "ffmpeg is required: sudo apt install ffmpeg"; exit 1; }
export DEVICE="${DEVICE:-cpu}" LANGUAGE="${SONG_LANGUAGE:-en}"
python -m app.worker &
worker=$!
trap 'kill $worker 2>/dev/null || true' EXIT
echo "Open http://localhost:${PORT:-8096}"
python -m app.web
