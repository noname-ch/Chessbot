"""Elo estimation (maximum a-posteriori Bradley-Terry with a weak prior)."""
import math
from collections import defaultdict

C = math.log(10) / 400


def expected(r, opp):
    return 1.0 / (1.0 + 10 ** ((opp - r) / 400))


def estimate(records, prior_mean=1200.0, prior_sd=700.0):
    """records: iterable of (opponent_elo, score). Returns (elo, standard_error).

    The weak prior keeps the estimate finite for 100% / 0% scores.
    """
    agg = defaultdict(lambda: [0.0, 0])
    for opp, s in records:
        agg[opp][0] += s
        agg[opp][1] += 1
    r = prior_mean
    h = -1 / prior_sd ** 2
    for _ in range(200):
        g = -(r - prior_mean) / prior_sd ** 2
        h = -1 / prior_sd ** 2
        for opp, (s, n) in agg.items():
            e = expected(r, opp)
            g += C * (s - n * e)
            h -= C * C * n * e * (1 - e)
        step = max(-300.0, min(300.0, -g / h))
        r += step
        if abs(step) < 0.01:
            break
    return r, math.sqrt(-1 / h)


def fit(games, fixed, prior_sd=700.0):
    """Joint ratings from games [(a, b, score_a)], with some players' ratings fixed (anchors)."""
    players = set(fixed)
    for a, b, _ in games:
        players.update((a, b))
    prior_mean = sum(fixed.values()) / len(fixed) if fixed else 1200.0
    rating = {p: fixed.get(p, prior_mean) for p in players}
    opp = defaultdict(list)
    for a, b, s in games:
        opp[a].append((b, s))
        opp[b].append((a, 1 - s))
    free = [p for p in players if p not in fixed]
    hess = {}
    for _ in range(60):
        delta = 0.0
        for p in free:
            r = rating[p]
            g = -(r - prior_mean) / prior_sd ** 2
            h = -1 / prior_sd ** 2
            for q, s in opp[p]:
                e = expected(r, rating[q])
                g += C * (s - e)
                h -= C * C * e * (1 - e)
            step = max(-200.0, min(200.0, -g / h))
            rating[p] = r + step
            hess[p] = h
            delta = max(delta, abs(step))
        if delta < 0.05:
            break
    out = {}
    for p in players:
        n = len(opp[p])
        score = sum(s for _, s in opp[p])
        out[p] = {
            "elo": round(rating[p]),
            "se": None if p in fixed else round(math.sqrt(-1 / hess.get(p, -1 / prior_sd ** 2))),
            "games": n, "score": score, "anchor": p in fixed,
        }
    return out
