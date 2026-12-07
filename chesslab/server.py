"""Local web server: JSON API + single-page UI."""
import chess
import chess.pgn
from flask import Flask, jsonify, request, send_from_directory

from . import arena, datasets, jobs, live, rating, testing, training
from . import bots as botreg
from .paths import ensure_dirs
from pathlib import Path

STATIC = Path(__file__).parent / "static"
app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024


class ApiError(Exception):
    pass


@app.errorhandler(ApiError)
@app.errorhandler(ValueError)
@app.errorhandler(KeyError)
def _err(e):
    msg = e.args[0] if e.args else str(e)
    return jsonify({"error": str(msg)}), 400


def body():
    return request.get_json(force=True, silent=True) or {}


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


# ------------------------------------------------------------------ state
@app.get("/api/state")
def state():
    specs = botreg.list_specs()
    return jsonify({
        "bots": specs,
        "datasets": datasets.list_datasets(),
        "jobs": [j.to_dict(full=False) for j in jobs.all_jobs()],
        "stockfish": botreg.stockfish_path(),
        "presets": {k: v["label"] for k, v in training.PRESETS.items()},
        "workers": arena.default_workers(),
        "defaults": botreg.DEFAULT_PARAMS,
    })


# ------------------------------------------------------------------- bots
PARAM_TYPES = {"depth": int, "time_limit": float, "qsearch": bool, "use_pst": bool, "temperature": float,
               "style_weight": float, "use_book": bool, "book_plies": int,
               "blunder_rate": float, "aggression": float}


def clean_params(p):
    out = {}
    for k, t in PARAM_TYPES.items():
        if k in p:
            out[k] = t(p[k])
    if "depth" in out:
        out["depth"] = max(0, min(8, out["depth"]))
    if "time_limit" in out:
        out["time_limit"] = max(0.05, min(30.0, out["time_limit"]))
    return out


@app.post("/api/bots")
def create_bot():
    b = body()
    name = (b.get("name") or "").strip() or "My bot"
    if b.get("clone_of"):
        spec = botreg.clone_bot(b["clone_of"], name)
    else:
        spec = botreg.create_engine_bot(name, clean_params(b.get("params", {})), b.get("description", ""))
    return jsonify(spec)


@app.patch("/api/bots/<bot_id>")
def edit_bot(bot_id):
    spec = botreg.get_spec(bot_id)
    b = body()
    if spec.get("builtin"):
        raise ApiError("built-in bots can't be edited - clone it first")
    changed = False
    if "name" in b and b["name"].strip():
        spec["name"] = b["name"].strip()
    if "description" in b:
        spec["description"] = b["description"]
    if "params" in b:
        new = {**spec["params"], **clean_params(b["params"])}
        if new != spec["params"]:
            spec["params"] = new
            changed = True
    if changed:
        botreg.bump_rev(spec)  # strength may have changed: old ratings no longer apply
    botreg.save_spec(spec)
    return jsonify(spec)


@app.delete("/api/bots/<bot_id>")
def delete_bot(bot_id):
    botreg.delete_bot(bot_id)
    return jsonify({"ok": True})


# --------------------------------------------------------------- datasets
@app.post("/api/datasets")
def upload_dataset():
    files = request.files.getlist("files")
    if not files:
        raise ApiError("no PGN file uploaded")
    text = "\n\n".join(f.read().decode("utf-8", "replace") for f in files)
    name = request.form.get("name") or ", ".join(f.filename for f in files)[:80]

    def run(job):
        job.update(0.05, "parsing PGN")
        games = datasets.parse_pgn(text, workers=arena.default_workers(), progress=lambda p, m: job.update(0.05 + 0.9 * p, m))
        if not games:
            raise ValueError("no valid standard chess games found in the upload")
        job.result = datasets.save_dataset(name, games, "upload")
        job.update(1.0, f"imported {len(games)} games")

    return jsonify(jobs.start("import", f"Import {name}", run).to_dict())


@app.post("/api/datasets/fetch")
def fetch_dataset():
    b = body()
    site, user = b.get("site"), (b.get("username") or "").strip()
    n = int(b.get("max_games", 500))
    if not user:
        raise ApiError("enter a username")

    def run(job):
        job.update(0.05, f"downloading games of {user} from {site}")
        text = datasets.fetch_lichess(user, n) if site == "lichess" else datasets.fetch_chesscom(user, n)
        job.update(0.4, "parsing")
        games = datasets.parse_pgn(text, workers=arena.default_workers())[-n:]
        if not games:
            raise ValueError(f"no standard games found for {user}")
        job.result = datasets.save_dataset(f"{user} ({site})", games, site, {"player_hint": user})
        job.update(1.0, f"imported {len(games)} games of {user}")

    return jsonify(jobs.start("import", f"Import {user} from {site}", run).to_dict())


@app.delete("/api/datasets/<ds_id>")
def delete_dataset(ds_id):
    datasets.delete_dataset(ds_id)
    return jsonify({"ok": True})


# --------------------------------------------------------------- training
@app.post("/api/train")
def train():
    b = body()
    ids = b.get("datasets") or []
    if not ids:
        raise ApiError("pick at least one dataset")
    name = (b.get("name") or "").strip() or "Trained bot"
    job = jobs.start("train", f"Train {name}", training.train_bot, name, ids,
                     player=(b.get("player") or None), preset=b.get("preset", "balanced"),
                     book_plies=int(b.get("book_plies", 16)), max_positions=int(b.get("max_positions", 20000)),
                     description=b.get("description", ""))
    return jsonify(job.to_dict())


@app.post("/api/selfplay")
def selfplay():
    b = body()
    spec = botreg.get_spec(b["bot"])
    job = jobs.start("selfplay", f"Self-play {spec['name']}", training.selfplay, b["bot"], int(b.get("games", 40)))
    return jsonify(job.to_dict())


# ------------------------------------------------------------------ tests
@app.post("/api/elotest")
def elotest():
    b = body()
    spec = botreg.get_spec(b["bot"])
    job = jobs.start("elotest", f"Elo test: {spec['name']}", testing.elo_test, b["bot"], int(b.get("games", 60)))
    return jsonify(job.to_dict())


@app.post("/api/tactics")
def tactics():
    b = body()
    spec = botreg.get_spec(b["bot"])
    return jsonify(jobs.start("tactics", f"Tactics: {spec['name']}", testing.tactics_test, b["bot"]).to_dict())


@app.post("/api/match")
def match():
    b = body()
    a, c = botreg.get_spec(b["a"]), botreg.get_spec(b["b"])
    job = jobs.start("match", f"{a['name']} vs {c['name']}", testing.match, b["a"], b["b"], int(b.get("games", 20)))
    return jsonify(job.to_dict())


@app.post("/api/tournament")
def tournament():
    b = body()
    ids = b.get("bots") or []
    if len(ids) < 2:
        raise ApiError("pick at least two bots")
    for i in ids:
        botreg.get_spec(i)
    job = jobs.start("tournament", f"Tournament ({len(ids)} bots)", testing.tournament, ids, int(b.get("games_per_pair", 4)))
    return jsonify(job.to_dict())


@app.get("/api/jobs")
def list_jobs():
    return jsonify([j.to_dict(full=False) for j in jobs.all_jobs()])


@app.get("/api/jobs/<job_id>")
def get_job(job_id):
    j = jobs.get(job_id)
    if not j:
        raise ApiError("job not found")
    return jsonify(j.to_dict())


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id):
    j = jobs.get(job_id)
    if j:
        j.cancel_event.set()
        j.message = "cancelling…"
    return jsonify({"ok": True})


# ------------------------------------------------------------- live games
@app.post("/api/live")
def live_new():
    b = body()
    white, black = b.get("white"), b.get("black")
    botreg.get_spec(white)
    botreg.get_spec(black)
    g = live.new_game(white, black, delay=float(b.get("delay", 0.0)))
    return jsonify(g.state())


@app.get("/api/live/<gid>")
def live_state(gid):
    return jsonify(live.get(gid).state())


@app.post("/api/live/<gid>/move")
def live_move(gid):
    g = live.get(gid)
    g.human_move(body()["uci"])
    return jsonify(g.state())


@app.post("/api/live/<gid>/<action>")
def live_action(gid, action):
    g = live.get(gid)
    if action == "undo":
        g.undo()
    elif action == "resign":
        g.resign()
    elif action == "abort":
        g.abort()
    else:
        raise ApiError("unknown action")
    return jsonify(g.state())


# ----------------------------------------------------- leaderboard & games
def _current_games():
    specs = {s["id"]: s for s in botreg.list_specs()}
    specs["human"] = {"id": "human", "rev": "human"}
    out = []
    for r in arena.read_results():
        w, b = specs.get(r["white"]), specs.get(r["black"])
        if not w or not b or r.get("white_rev") != w.get("rev") or r.get("black_rev") != b.get("rev"):
            continue  # bot deleted or changed since this game
        out.append(r)
    return out, specs


@app.get("/api/leaderboard")
def leaderboard():
    games, specs = _current_games()
    fixed = {sid: s["anchor_elo"] for sid, s in specs.items() if s.get("anchor_elo") is not None}
    played = []
    for r in games:
        s = arena.score_for(r, r["white"])
        if s is not None and r["white"] != r["black"]:
            played.append((r["white"], r["black"], s))
    ratings = rating.fit(played, fixed)
    rows = []
    for pid, v in ratings.items():
        if v["games"] == 0 and not v["anchor"]:
            continue
        s = specs.get(pid, {})
        rows.append({"id": pid, "name": s.get("name", "You" if pid == "human" else pid), "kind": s.get("kind", "human"), **v})
    rows.sort(key=lambda r: -r["elo"])
    return jsonify({"rows": rows, "games": len(played)})


@app.get("/api/games")
def list_games():
    bot = request.args.get("bot")
    rows = arena.read_results()
    if bot:
        rows = [r for r in rows if bot in (r["white"], r["black"])]
    names = {s["id"]: s["name"] for s in botreg.list_specs()}
    names["human"] = "You"
    out = [{k: r.get(k) for k in ("id", "ts", "white", "black", "result", "termination", "plies", "source")}
           | {"white_name": names.get(r["white"], r["white"]), "black_name": names.get(r["black"], r["black"])}
           for r in reversed(rows[-300:])]
    return jsonify(out)


@app.get("/api/games/<gid>")
def get_game(gid):
    r = arena.find_result(gid)
    if not r:
        raise ApiError("game not found")
    board = chess.Board()
    fens, sans = [board.fen()], []
    for u in r["moves"]:
        m = chess.Move.from_uci(u)
        sans.append(board.san(m))
        board.push(m)
        fens.append(board.fen())
    return jsonify({**r, "fens": fens, "sans": sans})


def run(host="127.0.0.1", port=8642):
    ensure_dirs()
    print(f"\n  ♞  ChessBot Lab running at http://{host}:{port}\n")
    app.run(host=host, port=port, threaded=True, debug=False)
