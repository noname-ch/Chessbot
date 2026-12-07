#!/usr/bin/env bash
# Start ChessBot Lab and open it in the browser.
cd "$(dirname "$0")" && exec uv run chesslab serve --open "$@"
