"""Uploaded / imported real games. Stored as compact JSON (moves in UCI) for fast training."""
import io
import json
import re
import time
import urllib.parse
import urllib.request
import uuid
from collections import Counter

import chess
import chess.pgn

from .paths import DATASETS_DIR

USER_AGENT = "chessbot-lab/0.1 (local chess bot trainer)"


def _parse_chunk(text: str):
    games = []
    stream = io.StringIO(text)
    while True:
        try:
            g = chess.pgn.read_game(stream)
        except Exception:
            continue
        if g is None:
            break
        h = g.headers
        variant = h.get("Variant", "Standard").lower()
        if variant not in ("standard", "chess", "from position", ""):
            continue
        if g.errors:
            continue
        board = g.board()
        start_fen = None if board.fen() == chess.STARTING_FEN else board.fen()
        moves = [m.uci() for m in g.mainline_moves()]
        if not moves:
            continue

        def elo(k):
            try:
                return int(h.get(k, ""))
            except ValueError:
                return None

        games.append({
            "white": h.get("White", "?"), "black": h.get("Black", "?"),
            "result": h.get("Result", "*"),
            "white_elo": elo("WhiteElo"), "black_elo": elo("BlackElo"),
            "date": h.get("UTCDate", h.get("Date", "")), "event": h.get("Event", ""),
            "tc": h.get("TimeControl", ""),
            "fen": start_fen, "moves": moves,
        })
    return games


def parse_pgn(text: str, workers: int = 8, progress=None):
    parts = re.split(r"\n(?=\[Event )", text.replace("\r\n", "\n"))
    chunk = max(1, len(parts) // (workers * 4) + 1)
    chunks = ["\n".join(parts[i:i + chunk]) for i in range(0, len(parts), chunk)]
    if len(parts) < 200:
        return _parse_chunk(text)
    from .arena import make_pool
    out = []
    with make_pool(workers) as ex:
        for i, res in enumerate(ex.map(_parse_chunk, chunks)):
            out.extend(res)
            if progress:
                progress((i + 1) / len(chunks), f"parsed {len(out)} games")
    return out


def _stats(games):
    players = Counter()
    elos = []
    results = Counter()
    for g in games:
        players[g["white"]] += 1
        players[g["black"]] += 1
        results[g["result"]] += 1
        elos += [e for e in (g["white_elo"], g["black_elo"]) if e]
    return {
        "games": len(games),
        "players": players.most_common(40),
        "avg_elo": round(sum(elos) / len(elos)) if elos else None,
        "results": dict(results),
    }


def save_dataset(name, games, source="upload", extra=None):
    ds_id = uuid.uuid4().hex[:10]
    meta = {"id": ds_id, "name": name, "source": source, "created": time.time(), **_stats(games), **(extra or {})}
    (DATASETS_DIR / f"{ds_id}.json").write_text(json.dumps({"games": games}))
    (DATASETS_DIR / f"{ds_id}.meta.json").write_text(json.dumps(meta))
    return meta


def list_datasets():
    out = []
    for p in sorted(DATASETS_DIR.glob("*.meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:
            pass
    return out


def get_meta(ds_id):
    return json.loads((DATASETS_DIR / f"{ds_id}.meta.json").read_text())


def load_games(ds_ids):
    games = []
    for ds_id in ds_ids:
        p = DATASETS_DIR / f"{ds_id}.json"
        if p.exists():
            games.extend(json.loads(p.read_text())["games"])
    return games


def delete_dataset(ds_id):
    for suffix in (".json", ".meta.json"):
        (DATASETS_DIR / f"{ds_id}{suffix}").unlink(missing_ok=True)


def player_games(games, player):
    """Yield (game, color) for games the player took part in (color None = use both sides)."""
    if not player:
        for g in games:
            yield g, None
        return
    p = player.lower()
    for g in games:
        if g["white"].lower() == p:
            yield g, chess.WHITE
        elif g["black"].lower() == p:
            yield g, chess.BLACK


# ---------------------------------------------------------------- importers
def _get(url, accept="application/x-chess-pgn"):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def fetch_lichess(username, max_games=500):
    q = urllib.parse.urlencode({"max": max_games, "rated": "true", "perfType": "bullet,blitz,rapid,classical"})
    return _get(f"https://lichess.org/api/games/user/{urllib.parse.quote(username)}?{q}")


def fetch_chesscom(username, max_games=500):
    user = urllib.parse.quote(username.lower())
    archives = json.loads(_get(f"https://api.chess.com/pub/player/{user}/games/archives", "application/json"))["archives"]
    pgns, count = [], 0
    for url in reversed(archives):
        text = _get(url + "/pgn")
        n = text.count("[Event ")
        pgns.append(text)
        count += n
        if count >= max_games:
            break
    return "\n\n".join(pgns)
