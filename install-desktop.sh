#!/usr/bin/env bash
# Adds ChessBot Lab to your app launcher (~/.local/share/applications).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
cat > "$APPS/chessbot-lab.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=ChessBot Lab
Comment=Train, test and battle chess bots
Exec="$DIR/launch.sh"
Path=$DIR
Icon=$DIR/assets/icon.svg
Terminal=false
Categories=Game;BoardGame;Education;
Keywords=chess;bot;elo;engine;
DESKTOP
update-desktop-database "$APPS" 2>/dev/null || true
echo "Installed $APPS/chessbot-lab.desktop"
