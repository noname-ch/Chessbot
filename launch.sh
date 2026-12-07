#!/usr/bin/env bash
# Launcher used by the desktop entry: starts the server in the background (if it isn't
# running yet) and opens the app window. Server output goes to data/server.log.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
PORT="${CHESSLAB_PORT:-8642}"
URL="http://127.0.0.1:$PORT"

if ! curl -fs "$URL/api/jobs" >/dev/null 2>&1; then
  mkdir -p data
  UV="$(command -v uv || echo "$HOME/.local/share/mise/shims/uv")"
  setsid "$UV" run chesslab serve --port "$PORT" >data/server.log 2>&1 < /dev/null &
  for _ in $(seq 1 100); do
    curl -fs "$URL/api/jobs" >/dev/null 2>&1 && break
    sleep 0.2
  done
fi

if command -v omarchy-launch-or-focus-webapp >/dev/null 2>&1; then
  exec omarchy-launch-or-focus-webapp "ChessBot Lab" "$URL"
else
  exec xdg-open "$URL"
fi
