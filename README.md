# ♞ ChessBot Lab

An RLBot-style lab for chess: **make bots, train them on real games, play against them,
let them fight each other, and measure their Elo.** Runs locally and uses all your CPU cores.

```bash
./run.sh            # or: uv run chesslab   → http://127.0.0.1:8642
./install-desktop.sh  # adds "ChessBot Lab" to your app launcher
./stop.sh           # stops the background server the launcher started
./get-stockfish.sh  # optional but recommended: official Stockfish → calibrated anchors + strong ladder bots
```

## What you can do

| Tab | |
|---|---|
| **Train** | Upload PGN files (export from lichess.org / chess.com) or import a user's public games by username. Pick a player and train a bot that plays like them. |
| **Bots** | The **opponent ladder** – 12 characters from Pip (~300, just learned the moves) to Titan (~3190) – plus all your bots: trained, engine, Python plugins, anchors. Edit strength (depth, time, randomness, style), clone, self-play train, delete. |
| **Play** | Play any bot (drag or click to move). Your results give *you* an Elo too. |
| **Arena** | Watch two bots live, run N-game matches, or round-robin tournaments with a crosstable. |
| **Elo Test** | Adaptive gauntlet vs anchor bots → maximum-likelihood Elo ± 95% CI, plus a mate-puzzle tactics test. |
| **Leaderboard** | Ratings fitted jointly from every game played in the lab. |

## How training works

From the selected games (only the chosen player's moves, if you pick one):

1. **Opening book** – the moves the player chose in the first N plies, with their frequencies.
2. **Move policy ("style")** – a conditional-logit model over ~450 move features (captures,
   checks, piece safety, development, favourite squares…) trained to predict the move the
   player actually made. *Move-match %* shows how often it predicts the real move.
3. **Evaluation** – 768 piece-square weights Texel-tuned so the eval predicts game results,
   regularized toward sane defaults.

The bot then runs an alpha-beta search (iterative deepening, quiescence, TT) with that
evaluation and mixes in the style prior. Presets: *imitate* (human-like, makes mistakes),
*balanced*, *strong*, *pure* (no search at all). **Self-play train** lets the bot play itself
and re-tunes the evaluation on the outcomes.

## Elo

All ratings in the lab are on **Stockfish's `UCI_Elo` scale**. The built-in anchors were
calibrated against Stockfish's limited-strength levels (220 games):

| Anchor | Random | Greedy | Novice | Casual | Club | Strong |
|---|---|---|---|---|---|---|
| Elo | 150 | 400 | 950 | 1300 | 1650 | 1900 |

With Stockfish installed (`./get-stockfish.sh`, or `stockfish` on your PATH) the lab adds
anchors at 1350/1600/1900/2200/2500 and the stronger ladder characters. Override any anchor
in `data/anchor_overrides.json`, e.g. `{"anchor-club": 1600}`. Editing a bot's parameters
resets its rating (old games no longer describe it).

**Opponent ladder.** Pip, Lottie, Bram, Nadia, Otto and Freya run on the lab's own engine
with personalities (blunder rate, aggression, randomness); their ratings were measured with
40–60 games each (±60). Sven → Titan are Stockfish at `UCI_Elo` 1750–3190.

## Write your own bot (like RLBot)

Drop a `.py` file into `bots/` – see `bots/example_bot.py`:

```python
import chess
from chesslab import BaseBot

class MyBot(BaseBot):
    name = "My bot"
    def choose_move(self, board: chess.Board) -> chess.Move:
        return next(iter(board.legal_moves))
```

Reload the page and it shows up everywhere (play, matches, Elo test).

## Use a bot outside the lab

Every bot speaks UCI, so you can load it into any chess GUI (Cute Chess, En Croissant…)
or run it on lichess via `lichess-bot`:

```bash
uv run chesslab list             # bot ids
uv run chesslab uci <bot-id>     # UCI engine on stdin/stdout
```

## Files

- `chesslab/` – engine (`search.py`, `evaluation.py`), learning (`policy.py`, `training.py`),
  games (`arena.py`, `live.py`), rating (`rating.py`, `testing.py`), web app (`server.py`, `static/`)
- `bots/` – your Python bots
- `data/` – datasets, trained models, results log (created on first run; `CHESSLAB_DATA` to move it)
