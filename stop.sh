#!/usr/bin/env bash
# Stops the background ChessBot Lab server started by launch.sh.
pkill -f "[b]in/chesslab serve" && echo "ChessBot Lab server stopped" || echo "not running"
