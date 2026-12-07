#!/usr/bin/env bash
# Downloads the official Stockfish release (x86-64 / arm64 Linux) into engines/stockfish.
# ChessBot Lab picks it up automatically: it adds calibrated Elo anchors and the stronger ladder bots.
set -euo pipefail
cd "$(dirname "$0")"
case "$(uname -m)" in
  x86_64) ASSET=stockfish-linux-x86-64-universal.tar.gz ;;
  aarch64|arm64) ASSET=stockfish-linux-arm64-universal.tar.gz ;;
  *) echo "No prebuilt Stockfish for $(uname -m); install it with your package manager." >&2; exit 1 ;;
esac
TAG="$(curl -fsSL https://api.github.com/repos/official-stockfish/Stockfish/releases/latest | grep -m1 '"tag_name"' | cut -d'"' -f4)"
echo "Downloading Stockfish $TAG ($ASSET)…"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
curl -fL --progress-bar -o "$TMP/sf.tar.gz" "https://github.com/official-stockfish/Stockfish/releases/download/$TAG/$ASSET"
tar -xzf "$TMP/sf.tar.gz" -C "$TMP"
mkdir -p engines
BIN="$(find "$TMP" -type f -name 'stockfish-*' ! -name '*.tar.gz' | head -1)"
install -m 755 "$BIN" engines/stockfish
cp "$TMP"/stockfish/Copying.txt engines/stockfish-COPYING.txt 2>/dev/null || true
echo "Installed: $(printf 'uci\nquit\n' | engines/stockfish | grep -m1 'id name')"
