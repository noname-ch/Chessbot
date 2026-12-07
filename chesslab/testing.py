"""Strength tests: adaptive Elo gauntlet vs anchor bots, matches, tournaments, tactics test."""
import json
import random
import time
from collections import defaultdict

import chess

from . import arena
from .arena import make_pool
from . import bots as botreg
from . import rating
from .datasets import list_datasets, load_games
from .paths import PUZZLES_FILE


# ------------------------------------------------------------- Elo gauntlet
def elo_test(job, bot_id, total_games=60, workers=None):
    workers = workers or arena.default_workers()
    spec = botreg.get_spec(bot_id)
    anchors = [(a["id"], a["anchor_elo"], a["name"]) for a in botreg.anchors() if a["id"] != bot_id]
    if not anchors:
        raise ValueError("no anchor bots available")
    anchors.sort(key=lambda a: a[1])
    records = []
    per_anchor = defaultdict(lambda: {"w": 0, "d": 0, "l": 0})
    history = []
    mid = sorted(a[1] for a in anchors)[len(anchors) // 2]
    est, se = rating.estimate([], prior_mean=mid)
    rev = spec.get("rev")
    games_done = 0
    while games_done < total_games and not job.cancelled():
        remaining = total_games - games_done
        batch = max(2, min(remaining, max(workers, 6)))
        # play the anchors closest to the current estimate (most informative games)
        near = sorted(anchors, key=lambda a: abs(a[1] - est))[:3]
        per = max(2, (batch // len(near)) // 2 * 2)
        pairings = []
        for aid, _, _ in near:
            pairings += arena.make_pairings(bot_id, aid, per)
        pairings = pairings[:max(2, remaining)]
        elo_of = {a[0]: a[1] for a in anchors}

        def on_result(r):
            nonlocal games_done, est, se
            if "error" in r:
                return
            s = arena.score_for(r, bot_id)
            if s is None:
                return
            arena.log_result(r, "elo-test")
            opp = r["black"] if r["white"] == bot_id else r["white"]
            records.append((elo_of[opp], s))
            per_anchor[opp]["w" if s == 1 else "d" if s == 0.5 else "l"] += 1
            games_done += 1
            est, se = rating.estimate(records, prior_mean=mid)
            history.append({"games": games_done, "elo": round(est), "se": round(se)})
            job.update(games_done / total_games, f"{games_done}/{total_games} games · estimate {est:.0f} ± {1.96 * se:.0f}",
                       elo=round(est), ci=round(1.96 * se), history=history,
                       anchors=[{"id": a[0], "name": a[2], "elo": a[1], **per_anchor[a[0]]} for a in anchors],
                       games=[{"id": r["id"], "white": r["white"], "black": r["black"], "result": r["result"]}]
                       + job.data.get("games", [])[:59])

        arena.run_games(pairings, on_result, cancel=job.cancel_event, workers=workers)

    if records:
        est, se = rating.estimate(records, prior_mean=mid)
        spec = botreg.get_spec(bot_id)
        result = {"elo": round(est), "ci95": round(1.96 * se), "games": len(records),
                  "score": sum(s for _, s in records), "date": time.time(), "rev": spec.get("rev")}
        if not spec.get("builtin") and spec.get("rev") == rev:  # bot unchanged during the test
            spec["elo_test"] = result
            botreg.save_spec(spec)
        job.result = result
        job.update(1.0 if not job.cancelled() else None,
                   f"Estimated Elo: {est:.0f} ± {1.96 * se:.0f} (95%) from {len(records)} games", elo=round(est), ci=round(1.96 * se))


# ------------------------------------------------------------------- match
def match(job, a, b, games=20, workers=None, source="match"):
    pairings = arena.make_pairings(a, b, games)
    score = {"a": 0.0, "w": 0, "d": 0, "l": 0, "n": 0}
    gl = []

    def on_result(r):
        if "error" in r:
            return
        s = arena.score_for(r, a)
        if s is None:
            return
        arena.log_result(r, source)
        score["a"] += s
        score["n"] += 1
        score["w" if s == 1 else "d" if s == 0.5 else "l"] += 1
        gl.insert(0, {"id": r["id"], "white": r["white"], "black": r["black"], "result": r["result"],
                      "termination": r["termination"], "plies": r["plies"]})
        n = score["n"]
        p = score["a"] / n
        diff = None
        if 0 < p < 1:
            import math
            diff = round(-400 * math.log10(1 / p - 1))
        job.update(n / games, f"{score['a']}/{n} for {botreg.get_spec(a)['name']}", score=dict(score),
                   elo_diff=diff, games=gl[:100])

    arena.run_games(pairings, on_result, cancel=job.cancel_event, workers=workers)
    job.result = {"score": score}


def tournament(job, bot_ids, games_per_pair=4, workers=None):
    pairings = []
    for i, a in enumerate(bot_ids):
        for b in bot_ids[i + 1:]:
            pairings += arena.make_pairings(a, b, games_per_pair)
    random.shuffle(pairings)
    table = {a: {b: [0.0, 0] for b in bot_ids if b != a} for a in bot_ids}
    played = []
    total = len(pairings)

    def on_result(r):
        if "error" in r:
            return
        sw = arena.score_for(r, r["white"])
        if sw is None:
            return
        arena.log_result(r, "tournament")
        w, b = r["white"], r["black"]
        table[w][b][0] += sw
        table[w][b][1] += 1
        table[b][w][0] += 1 - sw
        table[b][w][1] += 1
        played.append((w, b, sw))
        fixed = {s["id"]: s["anchor_elo"] for s in botreg.anchors() if s["id"] in bot_ids}
        ratings = rating.fit(played, fixed)
        standings = sorted(bot_ids, key=lambda x: -sum(v[0] for v in table[x].values()))
        job.update(len(played) / total, f"{len(played)}/{total} games",
                   table={a: {b: v for b, v in row.items()} for a, row in table.items()},
                   standings=[{"id": x, "points": sum(v[0] for v in table[x].values()),
                               "games": sum(v[1] for v in table[x].values()), **ratings.get(x, {})} for x in standings])

    arena.run_games(pairings, on_result, cancel=job.cancel_event, workers=workers)


# ------------------------------------------------------------------ tactics
def _mate_in_1_moves(board):
    out = []
    for m in board.legal_moves:
        board.push(m)
        if board.is_checkmate():
            out.append(m.uci())
        board.pop()
    return out


def _mate_in_2_moves(board):
    """All first moves that force mate in at most 2 (exhaustive)."""
    sols = []
    for m1 in list(board.legal_moves):
        board.push(m1)
        if board.is_checkmate():
            sols.append(m1.uci())
            board.pop()
            continue
        replies = list(board.legal_moves)
        ok = bool(replies)
        for r in replies:
            board.push(r)
            mated = False
            for m2 in board.legal_moves:
                board.push(m2)
                mated = board.is_checkmate()
                board.pop()
                if mated:
                    break
            board.pop()
            if not mated:
                ok = False
                break
        board.pop()
        if ok:
            sols.append(m1.uci())
    return sols


def _mine_game(moves):
    board = chess.Board()
    for u in moves:
        board.push(chess.Move.from_uci(u))
    if not board.is_checkmate():
        return []
    out = []
    b1 = board.copy()
    b1.pop()
    sols = _mate_in_1_moves(b1)
    if sols:
        out.append({"fen": b1.fen(), "type": "mate1", "solutions": sols})
    if len(board.move_stack) >= 3:
        b3 = board.copy()
        for _ in range(3):
            b3.pop()
        if not _mate_in_1_moves(b3):
            sols = _mate_in_2_moves(b3)
            if sols and len(sols) <= 3:
                out.append({"fen": b3.fen(), "type": "mate2", "solutions": sols})
    return out


def _gen_game(seed):
    r = arena.play_game("anchor-casual", "anchor-novice", opening=random.Random(seed).choice(arena.OPENINGS), seed=seed)
    return r["moves"] if r["termination"] == "checkmate" else None


def get_puzzles(job, want=60, workers=None):
    if PUZZLES_FILE.exists():
        puzzles = json.loads(PUZZLES_FILE.read_text())
        if len(puzzles) >= 20:  # delete data/puzzles.json to rebuild (e.g. after uploading more games)
            return puzzles
    workers = workers or arena.default_workers()
    job.update(0.02, "building puzzle set from your uploaded games")
    move_lists = [g["moves"] for g in load_games([d["id"] for d in list_datasets() if d.get("source") != "selfplay"])
                  if not g.get("fen") and g["moves"]]
    random.shuffle(move_lists)
    puzzles, seen = [], set()

    def add(ps):
        for p in ps:
            if p["fen"] not in seen:
                seen.add(p["fen"])
                puzzles.append(p)

    with make_pool(workers) as ex:
        for ps in ex.map(_mine_game, move_lists[:3000], chunksize=32):
            add(ps)
        seed = 0
        while len(puzzles) < want and seed < 400 and not job.cancelled():
            job.update(0.05 + 0.4 * len(puzzles) / want, f"generating puzzles from bot games ({len(puzzles)}/{want})")
            batch = list(ex.map(_gen_game, range(seed, seed + workers * 2)))
            seed += workers * 2
            for ps in ex.map(_mine_game, [m for m in batch if m]):
                add(ps)
    random.shuffle(puzzles)
    mate1 = [p for p in puzzles if p["type"] == "mate1"]
    mate2 = [p for p in puzzles if p["type"] == "mate2"]
    puzzles = mate1[: want // 2] + mate2[: want // 2]
    PUZZLES_FILE.write_text(json.dumps(puzzles))
    return puzzles


def _solve(args):
    bot_id, puzzle, seed = args
    bot = botreg.load_bot(bot_id, seed=seed)
    try:
        board = chess.Board(puzzle["fen"])
        t = time.perf_counter()
        m = bot.choose_move(board)
        return {"ok": m is not None and m.uci() in puzzle["solutions"], "move": m.uci() if m else None,
                "time": time.perf_counter() - t, **puzzle}
    finally:
        bot.close()


def tactics_test(job, bot_id, workers=None):
    puzzles = get_puzzles(job)
    if not puzzles:
        raise ValueError("couldn't build any puzzles")
    workers = workers or arena.default_workers()
    res = []
    stats = defaultdict(lambda: [0, 0])
    with make_pool(workers) as ex:
        for r in ex.map(_solve, [(bot_id, p, i) for i, p in enumerate(puzzles)]):
            if job.cancelled():
                break
            res.append(r)
            stats[r["type"]][0] += r["ok"]
            stats[r["type"]][1] += 1
            job.update(0.5 + 0.5 * len(res) / len(puzzles), f"solved {sum(x['ok'] for x in res)}/{len(res)}",
                       stats={k: {"solved": v[0], "total": v[1]} for k, v in stats.items()},
                       failed=[{"fen": x["fen"], "type": x["type"], "played": x["move"], "solutions": x["solutions"]}
                               for x in res if not x["ok"]][:30])
    total = sum(r["ok"] for r in res)
    result = {"solved": total, "total": len(res), "by_type": {k: {"solved": v[0], "total": v[1]} for k, v in stats.items()},
              "date": time.time()}
    spec = botreg.get_spec(bot_id)
    if not spec.get("builtin"):
        spec["tactics"] = result
        botreg.save_spec(spec)
    job.result = result
    job.update(1.0, f"{total}/{len(res)} puzzles solved")
