"""Running games between bots: single games, parallel batches, results log."""
import json
import multiprocessing
import os
import random
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed

import chess
import chess.pgn

from . import bots as botreg
from .paths import RESULTS_FILE, ensure_dirs

# Short, common opening lines so deterministic bots don't replay the same game over and over.
OPENINGS_SAN = [
    "e4 e5 Nf3 Nc6", "e4 e5 Nf3 Nc6 Bb5 a6", "e4 e5 Nf3 Nc6 Bc4 Bc5", "e4 e5 Nf3 Nf6",
    "e4 c5 Nf3 d6", "e4 c5 Nf3 Nc6", "e4 c5 Nf3 e6", "e4 c5 Nc3 Nc6", "e4 e6 d4 d5",
    "e4 c6 d4 d5", "e4 d5 exd5 Qxd5", "e4 Nf6", "e4 g6", "e4 e5 f4", "d4 d5 c4 e6",
    "d4 d5 c4 c6", "d4 d5 c4 dxc4", "d4 Nf6 c4 g6", "d4 Nf6 c4 e6 Nc3 Bb4", "d4 Nf6 Nf3 e6",
    "d4 d5 Bf4", "d4 f5", "c4 e5", "c4 c5", "Nf3 d5 g3", "b3 e5", "e4 d6 d4 Nf6", "d4 Nf6 c4 c5",
]


def _validate(lines):
    ok = []
    for line in lines:
        b = chess.Board()
        try:
            for san in line.split():
                b.push_san(san)
            ok.append(line)
        except ValueError:
            pass
    return ok


OPENINGS = _validate(OPENINGS_SAN)
_log_lock = threading.Lock()


def make_pool(workers):
    """Process pool safe to create from a multi-threaded server ('fork' can deadlock there)."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("forkserver"))


def default_workers():
    return max(1, min(16, (os.cpu_count() or 2) - 2))


def _material(board, color):
    v = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    return sum(v[p.piece_type] for p in board.piece_map().values() if p.color == color)


def play_game(white_id, black_id, opening=None, max_plies=300, on_move=None, stop=None,
              min_move_time=0.0, seed=None, white_bot=None, black_bot=None):
    """Play one game. Returns a result dict (also contains PGN and the move list)."""
    rng = random.Random(seed)
    players = {chess.WHITE: white_bot, chess.BLACK: black_bot}
    owned = []
    board = chess.Board()
    if opening:
        for san in opening.split():
            board.push_san(san)
    n_open = board.ply()
    termination = None
    result = "*"
    try:
        for color, bid in ((chess.WHITE, white_id), (chess.BLACK, black_id)):
            if players[color] is None:
                players[color] = botreg.load_bot(bid, seed=rng.randrange(1 << 30))
                owned.append(players[color])
            players[color].new_game(color)
        while True:
            if board.is_checkmate():
                result, termination = ("0-1" if board.turn else "1-0"), "checkmate"
                break
            if board.is_stalemate():
                result, termination = "1/2-1/2", "stalemate"
                break
            if board.is_insufficient_material():
                result, termination = "1/2-1/2", "insufficient material"
                break
            if board.halfmove_clock >= 100:
                result, termination = "1/2-1/2", "50-move rule"
                break
            if board.is_repetition(3):
                result, termination = "1/2-1/2", "threefold repetition"
                break
            if board.ply() >= max_plies:
                diff = _material(board, chess.WHITE) - _material(board, chess.BLACK)
                result = "1-0" if diff >= 5 else "0-1" if diff <= -5 else "1/2-1/2"
                termination = "adjudicated (move limit)"
                break
            if stop is not None and stop.is_set():
                termination = "aborted"
                break
            bot = players[board.turn]
            t0 = time.perf_counter()
            try:
                move = bot.choose_move(board.copy())
            except Exception as e:
                move, err = None, f"{type(e).__name__}: {e}"
            else:
                err = "illegal move" if move not in board.legal_moves else None
            if err:
                result = "0-1" if board.turn else "1-0"
                termination = f"{'white' if board.turn else 'black'} forfeits ({err})"
                break
            wait = min_move_time - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
            san = board.san(move)
            board.push(move)
            if on_move:
                on_move(board, move, san, getattr(bot, "last_info", None))
    finally:
        for b in owned:
            b.close()

    wspec, bspec = botreg.get_spec(white_id), botreg.get_spec(black_id)
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"Event": "ChessBot Lab", "White": wspec["name"], "Black": bspec["name"],
                         "Result": result, "Termination": termination or "",
                         "Date": time.strftime("%Y.%m.%d")})
    return {
        "id": uuid.uuid4().hex[:12], "ts": time.time(),
        "white": white_id, "black": black_id,
        "white_rev": wspec.get("rev"), "black_rev": bspec.get("rev"),
        "result": result, "termination": termination, "plies": board.ply(), "opening": opening,
        "book_plies": n_open, "moves": [m.uci() for m in board.move_stack], "pgn": str(game),
    }


def _worker(args):
    white, black, opening, seed = args
    return play_game(white, black, opening=opening, seed=seed)


def make_pairings(a, b, games, openings=None):
    """Pairs of games with colors swapped on the same opening."""
    openings = openings or OPENINGS
    ops = random.sample(openings, len(openings))
    out = []
    for i in range(games):
        op = ops[(i // 2) % len(ops)]
        w, bl = (a, b) if i % 2 == 0 else (b, a)
        out.append((w, bl, op, random.randrange(1 << 30)))
    return out


def run_games(pairings, on_result, cancel=None, workers=None):
    """Run games in parallel processes, calling on_result(result) as each one finishes."""
    workers = min(workers or default_workers(), max(1, len(pairings)))
    ex = make_pool(workers)
    try:
        futs = [ex.submit(_worker, p) for p in pairings]
        for f in as_completed(futs):
            if cancel is not None and cancel.is_set():
                break
            try:
                on_result(f.result())
            except Exception as e:  # a crashing bot shouldn't kill the whole match
                on_result({"error": f"{type(e).__name__}: {e}"})
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def score_for(result, bot_id):
    """Score (1 / 0.5 / 0) of bot_id in a result dict, None if not involved / unfinished."""
    r = result.get("result")
    if r not in ("1-0", "0-1", "1/2-1/2"):
        return None
    if r == "1/2-1/2":
        return 0.5
    white_won = r == "1-0"
    if result["white"] == bot_id:
        return 1.0 if white_won else 0.0
    if result["black"] == bot_id:
        return 0.0 if white_won else 1.0
    return None


# ----------------------------------------------------------------- results log
def log_result(result, source):
    if result.get("result") not in ("1-0", "0-1", "1/2-1/2"):
        return
    ensure_dirs()
    rec = {**result, "source": source}
    with _log_lock, open(RESULTS_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")


_cache = {"mtime": None, "rows": []}


def read_results():
    if not RESULTS_FILE.exists():
        return []
    mtime = RESULTS_FILE.stat().st_mtime
    if _cache["mtime"] != mtime:
        rows = []
        with open(RESULTS_FILE) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        _cache.update(mtime=mtime, rows=rows)
    return _cache["rows"]


def find_result(game_id):
    for r in reversed(read_results()):
        if r["id"] == game_id:
            return r
    return None
