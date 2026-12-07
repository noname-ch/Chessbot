"""Bot registry: built-in anchor bots, engine bots, trained bots, UCI engines and Python plugins."""
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import time
import uuid

import chess
import chess.engine
import numpy as np

from .base import BaseBot
from .evaluation import Evaluator, default_weights
from .paths import ANCHORS_FILE, BOTS_DIR, MODELS_DIR, PLUGINS_DIR, ROOT
from .policy import Policy
from .search import MATE, MATE_BOUND, Searcher, score_to_text

DEFAULT_PARAMS = {
    "depth": 3,            # search depth in plies (0 = pure policy / style, no search)
    "time_limit": 1.0,     # seconds per move (search stops early if exceeded)
    "qsearch": True,       # resolve captures at the leaves
    "use_pst": True,       # positional piece-square tables (False = material only)
    "temperature": 0.0,    # randomness in pawns: 0 = always best, 0.5+ = human-like mistakes
    "style_weight": 0.0,   # how strongly the learned policy (style) biases move choice
    "use_book": True,      # play the learned opening book
    "book_plies": 16,
    "blunder_rate": 0.0,   # chance per move to play a completely random move (beginner-style)
    "aggression": 0.0,     # bonus (pawns) for checks / captures / approaching the enemy king; <0 = cautious
}

# --------------------------------------------------------------- built-ins
# Anchor ratings were measured against Stockfish's UCI_Elo levels (220 games, Dec 2026; ±50-100):
#   Random 152, Greedy 394, Novice 935, Casual 1284, Club 1637, Strong 1881.
# So every rating in the lab is on Stockfish's UCI_Elo scale (anchored to computer rating
# lists). Override any anchor's rating in data/anchor_overrides.json:  {"anchor-club": 1600}
BUILTIN = [
    {"id": "anchor-random", "name": "Random Mover", "kind": "random", "anchor_elo": 150,
     "description": "Plays a uniformly random legal move."},
    {"id": "anchor-greedy", "name": "Greedy", "kind": "engine", "anchor_elo": 400,
     "params": {"depth": 1, "qsearch": False, "use_pst": False, "time_limit": 1.0},
     "description": "Grabs the most material right now; ignores recaptures."},
    {"id": "anchor-novice", "name": "Novice", "kind": "engine", "anchor_elo": 950,
     "params": {"depth": 1, "qsearch": True, "temperature": 0.35, "time_limit": 1.0},
     "description": "1-ply + captures, a bit random."},
    {"id": "anchor-casual", "name": "Casual", "kind": "engine", "anchor_elo": 1300,
     "params": {"depth": 2, "qsearch": True, "temperature": 0.15, "time_limit": 1.0},
     "description": "2-ply search with quiescence."},
    {"id": "anchor-club", "name": "Club", "kind": "engine", "anchor_elo": 1650,
     "params": {"depth": 3, "time_limit": 1.5},
     "description": "3-ply alpha-beta search."},
    {"id": "anchor-strong", "name": "Strong", "kind": "engine", "anchor_elo": 1900,
     "params": {"depth": 5, "time_limit": 3.0},
     "description": "Up to 5-ply iterative deepening, 3s per move."},
]
STOCKFISH_LEVELS = [1350, 1600, 1900, 2200, 2500]

# Opponent ladder: characters to play against, from total beginner to super-GM.
# est_elo: engine characters measured vs the anchors (40-60 games each, ±60); Stockfish ones = UCI_Elo.
LADDER = [
    {"id": "ladder-pip", "name": "Pip", "est_elo": 300,
     "params": {"depth": 1, "qsearch": False, "blunder_rate": 0.65, "temperature": 1.0},
     "description": "Just learned how the pieces move. Mostly moves at random."},
    {"id": "ladder-lottie", "name": "Lottie", "est_elo": 450,
     "params": {"depth": 1, "qsearch": False, "blunder_rate": 0.3, "temperature": 0.6, "aggression": 0.8},
     "description": "Loves giving check. Every check. Whether it's good or not."},
    {"id": "ladder-bram", "name": "Bram", "est_elo": 650,
     "params": {"depth": 1, "blunder_rate": 0.18, "temperature": 0.45, "aggression": -0.3},
     "description": "Cautious and slow, but still hangs a piece now and then."},
    {"id": "ladder-nadia", "name": "Nadia", "est_elo": 1000,
     "params": {"depth": 2, "blunder_rate": 0.08, "temperature": 0.35, "aggression": 0.6},
     "description": "Goes straight for your king. Sacrifices first, asks questions later."},
    {"id": "ladder-otto", "name": "Otto", "est_elo": 1150,
     "params": {"depth": 2, "blunder_rate": 0.03, "temperature": 0.2, "aggression": -0.4},
     "description": "Solid defender who loves to trade pieces and grind endgames."},
    {"id": "ladder-freya", "name": "Freya", "est_elo": 1500,
     "params": {"depth": 3, "temperature": 0.1, "aggression": 0.3, "time_limit": 1.5},
     "description": "Sharp club player with a nose for tactics."},
    {"id": "ladder-sven", "name": "Sven", "uci_elo": 1750, "description": "Strong club player. Punishes loose pieces."},
    {"id": "ladder-ada", "name": "Ada", "uci_elo": 2000, "description": "Expert. Positional, patient, rarely blunders."},
    {"id": "ladder-kasimir", "name": "Kasimir", "uci_elo": 2300, "description": "Master strength. Converts every small edge."},
    {"id": "ladder-imogen", "name": "Imogen", "uci_elo": 2600, "description": "Grandmaster. Good luck."},
    {"id": "ladder-greta", "name": "Greta", "uci_elo": 2900, "description": "Super-GM level."},
    {"id": "ladder-titan", "name": "Titan", "uci_elo": 3190, "description": "The strongest Stockfish level that still has a limiter. Basically unbeatable."},
]


def stockfish_path():
    """$CHESSLAB_STOCKFISH, then engines/stockfish (see get-stockfish.sh), then PATH."""
    local = ROOT / "engines" / "stockfish"
    if os.environ.get("CHESSLAB_STOCKFISH"):
        return os.environ["CHESSLAB_STOCKFISH"]
    if local.exists() and os.access(local, os.X_OK):
        return str(local)
    return shutil.which("stockfish")


def _builtin_specs():
    overrides = {}
    if ANCHORS_FILE.exists():
        try:
            overrides = json.loads(ANCHORS_FILE.read_text())
        except Exception:
            pass
    specs = []
    for b in BUILTIN:
        s = json.loads(json.dumps(b))
        s.update(builtin=True, rev="builtin")
        s["params"] = {**DEFAULT_PARAMS, "use_book": False, **s.get("params", {})}
        if s["id"] in overrides:
            s["anchor_elo"] = overrides[s["id"]]
        specs.append(s)
    sf = stockfish_path()
    if sf:
        for elo in STOCKFISH_LEVELS:
            bid = f"anchor-sf{elo}"
            specs.append({
                "id": bid, "name": f"Stockfish {elo}", "kind": "uci", "builtin": True, "rev": "builtin",
                "anchor_elo": overrides.get(bid, elo), "path": sf,
                "options": {"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 1, "Hash": 16},
                "params": {"time_limit": 0.1},
                "description": f"Stockfish limited to UCI_Elo {elo}.",
            })
    for lad in LADDER:
        s = json.loads(json.dumps(lad))
        s.update(builtin=True, rev="builtin", ladder=True)
        if "uci_elo" in s:
            if not sf:
                continue
            s.update(kind="uci", path=sf, est_elo=s["uci_elo"], params={"time_limit": 0.3},
                     options={"UCI_LimitStrength": True, "UCI_Elo": s["uci_elo"], "Threads": 1, "Hash": 16})
        else:
            s["kind"] = "engine"
            s["params"] = {**DEFAULT_PARAMS, "use_book": False, **s["params"]}
        specs.append(s)
    if sf:
        specs.append({
            "id": "stockfish-full", "name": "Stockfish (full strength)", "kind": "uci", "builtin": True,
            "rev": "builtin", "path": sf, "options": {"Threads": 1, "Hash": 64},
            "params": {"time_limit": 0.2}, "description": "Full-strength Stockfish, 0.2s/move.",
        })
    return specs


def _plugin_specs():
    specs = []
    for path in sorted(PLUGINS_DIR.glob("*.py")):
        if path.name.startswith("_"):
            continue
        base = {"kind": "python", "builtin": True, "file": str(path),
                "rev": hashlib.sha1(path.read_bytes()).hexdigest()[:10]}
        try:
            mod = _import_plugin(path)
            found = False
            for cname, cls in inspect.getmembers(mod, inspect.isclass):
                if issubclass(cls, BaseBot) and cls is not BaseBot and cls.__module__ == mod.__name__:
                    found = True
                    specs.append({**base, "id": f"py-{path.stem}-{cname}", "class": cname,
                                  "name": getattr(cls, "name", cname) or cname,
                                  "description": (inspect.getdoc(cls) or "").split("\n")[0]})
            if not found:
                specs.append({**base, "id": f"py-{path.stem}", "name": path.stem, "error": "no BaseBot subclass found"})
        except Exception as e:  # show broken plugins in the UI instead of crashing
            specs.append({**base, "id": f"py-{path.stem}", "name": path.stem, "error": f"{type(e).__name__}: {e}"})
    return specs


def _import_plugin(path):
    spec = importlib.util.spec_from_file_location(f"chesslab_plugin_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def list_specs():
    specs = _builtin_specs() + _plugin_specs()
    for p in sorted(BOTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
        try:
            s = json.loads(p.read_text())
            s["params"] = {**DEFAULT_PARAMS, **s.get("params", {})}
            specs.append(s)
        except Exception:
            pass
    return specs


def get_spec(bot_id):
    if bot_id == "human":
        return {"id": "human", "name": "You", "kind": "human", "rev": "human"}
    for s in list_specs():
        if s["id"] == bot_id:
            return s
    raise KeyError(f"unknown bot {bot_id}")


def anchors():
    return [s for s in list_specs() if s.get("anchor_elo") is not None]


def new_bot_id(name):
    slug = "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")[:24] or "bot"
    return f"{slug}-{uuid.uuid4().hex[:6]}"


def save_spec(spec):
    if spec.get("builtin"):
        raise ValueError("built-in bots can't be modified")
    (BOTS_DIR / f"{spec['id']}.json").write_text(json.dumps(spec, indent=1))


def bump_rev(spec):
    spec["rev"] = uuid.uuid4().hex[:8]
    spec.pop("elo_test", None)  # old test results no longer describe this bot
    spec.pop("tactics", None)


def create_engine_bot(name, params, description=""):
    spec = {"id": new_bot_id(name), "name": name, "kind": "engine", "created": time.time(),
            "params": {**DEFAULT_PARAMS, **params}, "description": description}
    bump_rev(spec)
    save_spec(spec)
    return spec


def clone_bot(bot_id, name=None):
    src = get_spec(bot_id)
    if src["kind"] not in ("engine", "trained"):
        raise ValueError("only engine and trained bots can be cloned")
    spec = json.loads(json.dumps(src))
    for k in ("builtin", "anchor_elo", "elo_test"):
        spec.pop(k, None)
    spec["name"] = name or f"{src['name']} (copy)"
    spec["id"] = new_bot_id(spec["name"])
    spec["created"] = time.time()
    if src["kind"] == "trained":
        spec["model"] = src.get("model", src["id"])  # share the trained weights
    bump_rev(spec)
    save_spec(spec)
    return spec


def delete_bot(bot_id):
    spec = get_spec(bot_id)
    if spec.get("builtin"):
        raise ValueError("built-in bots can't be deleted")
    (BOTS_DIR / f"{bot_id}.json").unlink(missing_ok=True)
    model = spec.get("model", bot_id)
    still_used = any(s.get("model", s["id"]) == model for s in list_specs() if s["id"] != bot_id)
    if not still_used and (MODELS_DIR / model).exists():
        shutil.rmtree(MODELS_DIR / model)


# --------------------------------------------------------------- runtime bots
class RandomBot(BaseBot):
    name = "Random Mover"

    def choose_move(self, board):
        return random.choice(list(board.legal_moves))


class Book:
    def __init__(self, table):
        self.table = table

    def probe(self, board, rng):
        entry = self.table.get(board.epd())
        if not entry:
            return None
        legal = {m.uci() for m in board.legal_moves}
        options = [(u, c) for u, c in entry.items() if u in legal]
        if not options:
            return None
        total = sum(c for _, c in options)
        r = rng.random() * total
        for u, c in options:
            r -= c
            if r <= 0:
                return chess.Move.from_uci(u), c, total
        return chess.Move.from_uci(options[-1][0]), options[-1][1], total


def _utility(score):
    """Search score -> utility in pawns. Mates dominate, faster mates are better."""
    if score >= MATE_BOUND:
        return max(30.0, 60 - (MATE - score) * 0.5)
    if score <= -MATE_BOUND:
        return min(-30.0, -60 + (MATE + score) * 0.5)
    return max(-20.0, min(20.0, score / 100))


def _aggression(board, m):
    """How 'aggressive' a move is: checks, captures, closing in on the enemy king."""
    a = 0.0
    if board.gives_check(m):
        a += 1.0
    if board.is_capture(m):
        a += 0.5
    ek = board.king(not board.turn)
    if ek is not None:
        a += 0.15 * (chess.square_distance(m.from_square, ek) - chess.square_distance(m.to_square, ek))
    return a


class EngineBot(BaseBot):
    """Search-based bot. Trained bots are EngineBots with learned eval/policy/book."""

    def __init__(self, params, weights=None, policy=None, book=None, seed=None):
        super().__init__(params)
        self.p = {**DEFAULT_PARAMS, **params}
        w = weights if weights is not None else default_weights(self.p["use_pst"])
        self.searcher = Searcher(Evaluator(w), max_depth=int(self.p["depth"]),
                                 time_limit=float(self.p["time_limit"]), qsearch=bool(self.p["qsearch"]))
        self.policy = policy
        self.book = book
        self.rng = random.Random(seed)

    def choose_move(self, board):
        p = self.p
        if self.book and p["use_book"] and board.ply() < p["book_plies"]:
            hit = self.book.probe(board, self.rng)
            if hit:
                m, c, total = hit
                self.last_info = {"source": "book", "text": f"book move ({c}/{total} games)"}
                return m
        if p["blunder_rate"] and self.rng.random() < float(p["blunder_rate"]):
            self.last_info = {"source": "blunder", "text": "random move (blunder)"}
            return self.rng.choice(list(board.legal_moves))
        style = float(p["style_weight"]) if self.policy else 0.0
        temp = float(p["temperature"])
        aggr = float(p["aggression"])
        prior = self.policy.probs(board) if self.policy else None

        if int(p["depth"]) <= 0 and prior:
            # pure imitation: temperature 0 = most likely human move, 1 = sample the learned distribution
            util = {m: math.log(pr + 1e-9) for m, pr in prior.items()}
            move = self._pick(util, temp)
            self.last_info = {"source": "policy", "text": f"style move (p={prior[move]:.2f})"}
            return move

        margin = int(min(600, 30 + 250 * style + 300 * temp + 150 * abs(aggr))) if (style or temp or aggr) else 0
        res = self.searcher.search(board, margin=margin, prior=prior)
        if res.move is None:
            return random.choice(list(board.legal_moves))
        util = {}
        best_u = _utility(res.score)
        for m, s in res.scores.items():
            u = _utility(s)
            if m in res.failed_low:  # only an upper bound is known: rank clearly below the window
                u = min(u, best_u - res.margin / 100 - 3)
            if prior and style:
                u += style * math.log(prior.get(m, 1e-6) + 1e-6)
            if aggr:
                u += aggr * _aggression(board, m)
            util[m] = u
        move = self._pick(util, temp)
        best_score = res.scores.get(move, res.score)
        self.last_info = {"source": "search", "eval": best_score, "text":
                          f"eval {score_to_text(best_score)} · depth {res.depth} · {res.nodes} nodes · {res.elapsed:.2f}s"}
        return move

    def _pick(self, util, temp):
        moves = list(util)
        u = np.array([util[m] for m in moves]) + np.array([self.rng.random() * 1e-3 for _ in moves])
        if temp <= 0:
            return moves[int(np.argmax(u))]
        z = (u - u.max()) / temp
        pr = np.exp(z)
        pr /= pr.sum()
        return moves[int(np.searchsorted(np.cumsum(pr), self.rng.random() * 0.999999))]


class UciBot(BaseBot):
    def __init__(self, spec):
        super().__init__(spec)
        self.engine = chess.engine.SimpleEngine.popen_uci(spec["path"])
        opts = {k: v for k, v in spec.get("options", {}).items() if k in self.engine.options}
        if opts:
            self.engine.configure(opts)
        self.limit = chess.engine.Limit(time=float(spec.get("params", {}).get("time_limit", 0.1)))

    def choose_move(self, board):
        r = self.engine.play(board, self.limit, info=chess.engine.INFO_SCORE)
        sc = r.info.get("score")
        if sc is not None:
            cp = sc.pov(board.turn).score(mate_score=100000)
            self.last_info = {"source": "uci", "eval": cp, "text": f"eval {score_to_text(cp)}"}
        return r.move

    def close(self):
        try:
            self.engine.quit()
        except Exception:
            pass


def load_model(model_id):
    d = MODELS_DIR / model_id
    weights = policy = book = None
    if (d / "eval.npy").exists():
        weights = np.load(d / "eval.npy")
    if (d / "policy.npy").exists():
        policy = Policy(np.load(d / "policy.npy"))
    if (d / "book.json").exists():
        book = Book(json.loads((d / "book.json").read_text()))
    return weights, policy, book


def load_bot(bot_id, seed=None) -> BaseBot:
    spec = get_spec(bot_id)
    kind = spec["kind"]
    if kind == "random":
        return RandomBot()
    if kind == "engine":
        return EngineBot(spec["params"], seed=seed)
    if kind == "trained":
        weights, policy, book = load_model(spec.get("model", spec["id"]))
        return EngineBot(spec["params"], weights=weights, policy=policy, book=book, seed=seed)
    if kind == "uci":
        return UciBot(spec)
    if kind == "python":
        if spec.get("error"):
            raise RuntimeError(spec["error"])
        from pathlib import Path
        mod = _import_plugin(Path(spec["file"]))
        return getattr(mod, spec["class"])(spec.get("config"))
    raise ValueError(f"bot {bot_id} of kind {kind} can't be loaded")

