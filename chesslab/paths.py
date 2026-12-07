"""Filesystem layout. Everything the lab creates lives under data/."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CHESSLAB_DATA", ROOT / "data"))
BOTS_DIR = DATA / "bots"          # one JSON per user bot
MODELS_DIR = DATA / "models"      # trained weights / books, one folder per bot
DATASETS_DIR = DATA / "datasets"  # uploaded / imported games
RESULTS_FILE = DATA / "results.jsonl"  # every finished bot game
PUZZLES_FILE = DATA / "puzzles.json"
ANCHORS_FILE = DATA / "anchor_overrides.json"
PLUGINS_DIR = Path(os.environ.get("CHESSLAB_PLUGINS", ROOT / "bots"))  # your own Python bots


def ensure_dirs():
    for d in (DATA, BOTS_DIR, MODELS_DIR, DATASETS_DIR, PLUGINS_DIR):
        d.mkdir(parents=True, exist_ok=True)
