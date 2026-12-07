"""Training bots from real games.

Three things are learned from the uploaded games:
  1. Opening book   - which moves the player chose in the first N plies.
  2. Move policy    - imitation learning: predict the move the player made (style).
  3. Evaluation     - Texel tuning: adjust piece-square weights so the evaluation predicts
                      game results; regularized toward the default weights so small datasets
                      can't wreck it.
Self-play can further tune the evaluation from the bot's own games.
"""
import json
import random
import time
from collections import defaultdict

import chess
import numpy as np

from . import arena
from .arena import make_pool
from . import bots as botreg
from .datasets import load_games, get_meta, player_games, save_dataset
from .evaluation import NUM_WEIGHTS, default_weights, texel_features
from .paths import MODELS_DIR
from .policy import NUM_FEATURES, Policy, move_features, position_context

PRESETS = {
    "imitate": {"depth": 1, "style_weight": 1.0, "temperature": 0.5, "time_limit": 1.0,
                "label": "Human-like: mostly plays like the player, makes human mistakes"},
    "balanced": {"depth": 2, "style_weight": 0.5, "temperature": 0.2, "time_limit": 1.0,
                 "label": "Balanced: player's style, decent tactics"},
    "strong": {"depth": 4, "style_weight": 0.15, "temperature": 0.0, "time_limit": 2.0,
               "label": "Strong: search decides, style only breaks ties"},
    "pure": {"depth": 0, "style_weight": 1.0, "temperature": 1.0, "time_limit": 1.0,
             "label": "Pure imitation: no search at all, samples the learned move distribution"},
}
RESULT_VALUE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def _replay(g):
    board = chess.Board(g["fen"]) if g.get("fen") else chess.Board()
    for u in g["moves"]:
        m = chess.Move.from_uci(u)
        if m not in board.legal_moves:
            return
        yield board, m
        board.push(m)


# ------------------------------------------------------------------ book
def build_book(selected, book_plies):
    table = defaultdict(lambda: defaultdict(int))
    for g, color in selected:
        if g.get("fen"):
            continue
        for board, m in _replay(g):
            if board.ply() >= book_plies:
                break
            if color is None or board.turn == color:
                table[board.epd()][m.uci()] += 1
    return {k: dict(v) for k, v in table.items()}


# ---------------------------------------------------------------- policy
def _policy_task(task):
    g, color, keep_prob, seed = task
    rng = random.Random(seed)
    idx, val, row_nnz, pos_rows, targets = [], [], [], [], []
    for board, played in _replay(g):
        if color is not None and board.turn != color:
            continue
        if rng.random() > keep_prob:
            continue
        moves = list(board.legal_moves)
        if len(moves) < 2:
            continue
        ctx = position_context(board)
        for i, m in enumerate(moves):
            fi, fv = move_features(board, m, ctx)
            idx += fi
            val += fv
            row_nnz.append(len(fi))
            if m == played:
                targets.append(i)
        pos_rows.append(len(moves))
    return (np.array(idx, np.int32), np.array(val, np.float32), np.array(row_nnz, np.int32),
            np.array(pos_rows, np.int32), np.array(targets, np.int32))


def _adam(w, grad, state, lr, b1=0.9, b2=0.999):
    state["t"] += 1
    state["m"] = b1 * state["m"] + (1 - b1) * grad
    state["v"] = b2 * state["v"] + (1 - b2) * grad * grad
    mh = state["m"] / (1 - b1 ** state["t"])
    vh = state["v"] / (1 - b2 ** state["t"])
    return w - lr * mh / (np.sqrt(vh) + 1e-8)


def train_policy(selected, max_positions, workers, progress, iters=200):
    total_moves = sum((len(g["moves"]) // (2 if c is not None else 1)) for g, c in selected) or 1
    keep = min(1.0, max_positions / total_moves)
    tasks = [(g, c, keep, random.randrange(1 << 30)) for g, c in selected]
    parts = []
    with make_pool(workers) as ex:
        for i, r in enumerate(ex.map(_policy_task, tasks, chunksize=16)):
            parts.append(r)
            if i % 50 == 0:
                progress(0.15 + 0.25 * i / len(tasks), f"extracting move features ({i}/{len(tasks)} games)")
    parts = [p for p in parts if len(p[3])]
    if not parts:
        return None, {}
    idx = np.concatenate([p[0] for p in parts])
    val = np.concatenate([p[1] for p in parts])
    row_nnz = np.concatenate([p[2] for p in parts])
    pos_rows = np.concatenate([p[3] for p in parts])
    targets = np.concatenate([p[4] for p in parts])
    R, P = len(row_nnz), len(pos_rows)
    row_of_nnz = np.repeat(np.arange(R), row_nnz)
    pos_of_row = np.repeat(np.arange(P), pos_rows)
    pos_start = np.concatenate([[0], np.cumsum(pos_rows)[:-1]])
    target_row = pos_start + targets
    rng = np.random.default_rng(0)
    is_val = rng.random(P) < 0.1
    wpos = (~is_val).astype(np.float64)
    n_train = max(1.0, wpos.sum())

    w = np.zeros(NUM_FEATURES)
    state = {"t": 0, "m": np.zeros_like(w), "v": np.zeros_like(w)}
    l2 = 2e-4
    for it in range(iters):
        z = np.bincount(row_of_nnz, weights=w[idx] * val, minlength=R)
        zmax = np.maximum.reduceat(z, pos_start)
        e = np.exp(z - zmax[pos_of_row])
        s = np.add.reduceat(e, pos_start)
        p = e / s[pos_of_row]
        gz = p * wpos[pos_of_row]
        gz[target_row] -= wpos
        gz /= n_train
        grad = np.bincount(idx, weights=val * gz[row_of_nnz], minlength=NUM_FEATURES) + l2 * w
        w = _adam(w, grad, state, lr=0.05)
        if it % 20 == 0:
            progress(0.4 + 0.3 * it / iters, f"training move policy (step {it}/{iters})")

    # metrics on held-out positions
    z = np.bincount(row_of_nnz, weights=w[idx] * val, minlength=R)
    zmax = np.maximum.reduceat(z, pos_start)
    e = np.exp(z - zmax[pos_of_row])
    s = np.add.reduceat(e, pos_start)
    p = e / s[pos_of_row]
    rank = np.zeros(P, int)
    tz = z[target_row]
    np.add.at(rank, pos_of_row, (z > tz[pos_of_row]).astype(int))
    v = is_val if is_val.sum() >= 20 else np.ones(P, bool)
    stats = {
        "positions": int(P),
        "top1": round(float((rank[v] == 0).mean()), 3),
        "top3": round(float((rank[v] < 3).mean()), 3),
        "random_baseline": round(float((1.0 / pos_rows[v]).mean()), 3),
        "nll": round(float(-np.log(p[target_row][v] + 1e-12).mean()), 3),
    }
    return w, stats


# ------------------------------------------------------------------ eval
def _texel_task(task):
    g, seed = task
    y = RESULT_VALUE.get(g["result"])
    if y is None:
        return []
    rng = random.Random(seed)
    out = []
    for board, _ in _replay(g):
        if board.ply() < 8 or board.is_check() or rng.random() > 0.5:
            continue
        idx, val = texel_features(board)
        out.append((idx, val, y))
    return out


def tune_eval(games, prior, max_positions, workers, progress, iters=300, reg=1e-4, p0=0.7, p1=0.95):
    tasks = [(g, random.randrange(1 << 30)) for g in games]
    rows = []
    with make_pool(workers) as ex:
        for i, r in enumerate(ex.map(_texel_task, tasks, chunksize=16)):
            rows.extend(r)
            if i % 50 == 0:
                progress(p0 + (p1 - p0) * 0.3 * i / max(1, len(tasks)), f"collecting positions for eval tuning ({len(rows)})")
    if len(rows) < 200:
        return prior.copy(), {"positions": len(rows), "note": "too few positions, kept default evaluation"}
    random.shuffle(rows)
    rows = rows[:max_positions]
    P = len(rows)
    I = np.zeros((P, 64), np.int32)
    V = np.zeros((P, 64), np.float32)
    y = np.zeros(P)
    for i, (idx, val, res) in enumerate(rows):
        I[i, :len(idx)] = idx
        V[i, :len(val)] = val
        y[i] = res
    is_val = np.random.default_rng(1).random(P) < 0.1
    tr = ~is_val
    c = np.log(10) / 400

    def mse(w, k, mask):
        e = (w[I[mask]] * V[mask]).sum(1)
        p = 1 / (1 + np.exp(-k * c * e))
        return float(((p - y[mask]) ** 2).mean())

    k = min(np.arange(0.2, 2.01, 0.1), key=lambda k: mse(prior, k, tr))
    before = mse(prior, k, is_val)
    w = prior.copy()
    state = {"t": 0, "m": np.zeros_like(w), "v": np.zeros_like(w)}
    It, Vt, yt = I[tr], V[tr], y[tr]
    for it in range(iters):
        e = (w[It] * Vt).sum(1)
        p = 1 / (1 + np.exp(-k * c * e))
        dl = 2 * (p - yt) * p * (1 - p) * k * c
        grad = np.bincount(It.ravel(), weights=(Vt * dl[:, None]).ravel(), minlength=NUM_WEIGHTS)
        grad += 2 * reg * (w - prior)
        w = _adam(w, grad, state, lr=1.5)
        w = np.clip(w, prior - 150, prior + 150)
        if it % 25 == 0:
            progress(p0 + (p1 - p0) * (0.3 + 0.7 * it / iters), f"tuning evaluation (step {it}/{iters})")
    after = mse(w, k, is_val)
    return w, {"positions": P, "k": round(float(k), 2), "mse_before": round(before, 4), "mse_after": round(after, 4)}


# ------------------------------------------------------------------ jobs
def train_bot(job, name, dataset_ids, player=None, preset="balanced", book_plies=16,
              max_positions=20000, description="", workers=None):
    workers = workers or arena.default_workers()
    progress = job.update
    progress(0.02, "loading games")
    games = load_games(dataset_ids)
    selected = list(player_games(games, player))
    if not selected:
        raise ValueError("no games found for that selection" + (f" (player '{player}')" if player else ""))
    if job.cancelled():
        return
    elos = []
    for g, color in selected:
        if color is not None:
            e = g["white_elo"] if color == chess.WHITE else g["black_elo"]
            if e:
                elos.append(e)

    progress(0.08, f"building opening book from {len(selected)} games")
    book = build_book(selected, book_plies)

    progress(0.15, "extracting move features")
    policy_w, pstats = train_policy(selected, max_positions, workers, progress)
    if job.cancelled():
        return

    eval_games = [g for g, _ in selected]
    w, estats = tune_eval(eval_games, default_weights(), max_positions * 3, workers, progress)
    if job.cancelled():
        return

    progress(0.97, "saving bot")
    bot_id = botreg.new_bot_id(name)
    d = MODELS_DIR / bot_id
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "eval.npy", w)
    if policy_w is not None:
        np.save(d / "policy.npy", policy_w)
    (d / "book.json").write_text(json.dumps(book))
    params = {k: v for k, v in PRESETS.get(preset, PRESETS["balanced"]).items() if k != "label"}
    params.update(use_book=True, book_plies=book_plies)
    spec = {
        "id": bot_id, "name": name, "kind": "trained", "created": time.time(), "model": bot_id,
        "description": description or (f"Trained on {player}'s games" if player else "Trained on uploaded games"),
        "params": {**botreg.DEFAULT_PARAMS, **params},
        "training": {
            "datasets": [get_meta(i)["name"] for i in dataset_ids], "dataset_ids": dataset_ids,
            "player": player, "games": len(selected),
            "source_elo": round(sum(elos) / len(elos)) if elos else None,
            "book_positions": len(book), "policy": pstats, "eval": estats,
            "style": Policy(policy_w).top_features() if policy_w is not None else [],
            "selfplay_games": 0,
        },
    }
    botreg.bump_rev(spec)
    botreg.save_spec(spec)
    job.result = {"bot": spec}
    progress(1.0, f"trained '{name}': move-match {pstats.get('top1', 0) * 100:.0f}% "
                  f"(random guessing {pstats.get('random_baseline', 0) * 100:.0f}%)")


def selfplay(job, bot_id, games=40, workers=None):
    """Play the bot against itself, then re-tune its evaluation on the outcomes."""
    spec = botreg.get_spec(bot_id)
    if spec["kind"] != "trained":
        raise ValueError("self-play training works on trained bots")
    results = []
    pairings = arena.make_pairings(bot_id, bot_id, games)

    def on_result(r):
        if "error" not in r:
            results.append(r)
        job.update(0.7 * len(results) / games, f"self-play game {len(results)}/{games}")

    arena.run_games(pairings, on_result, cancel=job.cancel_event, workers=workers)
    if job.cancelled():
        return
    sp_games = [{"white": "self", "black": "self", "result": r["result"], "white_elo": None, "black_elo": None,
                 "date": "", "event": "self-play", "tc": "", "fen": None, "moves": r["moves"]} for r in results]
    meta = save_dataset(f"Self-play: {spec['name']}", sp_games, source="selfplay", extra={"bot": bot_id})
    model = spec.get("model", bot_id)
    if model != bot_id:  # a clone sharing weights: give it its own copy before changing them
        import shutil
        shutil.copytree(MODELS_DIR / model, MODELS_DIR / bot_id, dirs_exist_ok=True)
        model = bot_id
        spec["model"] = model
        botreg.save_spec(spec)
    weights, _, _ = botreg.load_model(model)
    prior = weights if weights is not None else default_weights()
    # include the bot's earlier self-play games too
    from .datasets import list_datasets
    ids = [m["id"] for m in list_datasets() if m.get("bot") == bot_id]
    w, estats = tune_eval(load_games(ids), prior, 60000, workers or arena.default_workers(), job.update,
                          iters=200, reg=3e-4, p0=0.7, p1=0.98)
    np.save(MODELS_DIR / model / "eval.npy", w)
    spec = botreg.get_spec(bot_id)
    spec["training"]["selfplay_games"] = spec["training"].get("selfplay_games", 0) + len(results)
    spec["training"]["selfplay_eval"] = estats
    botreg.bump_rev(spec)
    botreg.save_spec(spec)
    job.result = {"bot": spec, "dataset": meta}
    job.update(1.0, f"self-play done: {len(results)} games, eval tuned on {estats.get('positions')} positions")
