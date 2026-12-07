"""Interactive games in the UI: human vs bot, and watchable bot vs bot games."""
import threading
import time
import uuid

import chess
import chess.pgn

from . import arena
from . import bots as botreg

_games = {}
_lock = threading.Lock()


class LiveGame:
    def __init__(self, white, black, delay=0.0):
        self.id = uuid.uuid4().hex[:10]
        self.white, self.black = white, black
        self.delay = delay
        self.board = chess.Board()
        self.sans = []
        self.infos = []      # bot info per ply
        self.result = None
        self.termination = None
        self.thinking = False
        self.error = None
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.bots = {}
        self.updated = time.time()
        self.thread = None
        for color, pid in ((chess.WHITE, white), (chess.BLACK, black)):
            if pid != "human":
                self.bots[color] = botreg.load_bot(pid)
                self.bots[color].new_game(color)
        self._maybe_bot_turn()

    # ----------------------------------------------------------------- state
    def player(self, color):
        return self.white if color == chess.WHITE else self.black

    def state(self):
        with self.lock:
            b = self.board
            last = b.peek().uci() if b.move_stack else None
            human_turn = self.result is None and self.player(b.turn) == "human"
            return {
                "id": self.id, "white": self.white, "black": self.black, "fen": b.fen(), "turn": "w" if b.turn else "b",
                "sans": self.sans, "last": last, "check": b.is_check(), "thinking": self.thinking,
                "legal": [m.uci() for m in b.legal_moves] if human_turn else [],
                "result": self.result, "termination": self.termination, "infos": self.infos[-2:],
                "error": self.error, "ply": b.ply(),
            }

    def pgn(self):
        g = chess.pgn.Game.from_board(self.board)
        g.headers.update({"Event": "ChessBot Lab", "White": botreg.get_spec(self.white)["name"],
                          "Black": botreg.get_spec(self.black)["name"], "Result": self.result or "*"})
        return str(g)

    # ----------------------------------------------------------------- moves
    def human_move(self, uci):
        with self.lock:
            if self.result or self.player(self.board.turn) != "human":
                raise ValueError("not your turn")
            m = chess.Move.from_uci(uci)
            if m not in self.board.legal_moves:
                raise ValueError("illegal move")
            self._push(m, None)
        self._maybe_bot_turn()

    def undo(self):
        with self.lock:
            if self.thinking:
                raise ValueError("wait for the bot to move")
            if self.result:
                raise ValueError("game is over")
            # take back to the last position where it's the human's turn
            n = 0
            while self.board.move_stack and n < 2:
                self.board.pop()
                self.sans.pop()
                self.infos.pop()
                n += 1
                if self.player(self.board.turn) == "human":
                    break
            self.updated = time.time()
        self._maybe_bot_turn()

    def resign(self, color=None):
        with self.lock:
            if self.result:
                return
            if color is None:
                color = chess.WHITE if self.white == "human" else chess.BLACK
            self._finish("0-1" if color == chess.WHITE else "1-0", f"{'white' if color else 'black'} resigned")

    def abort(self):
        self.stop.set()
        with self.lock:
            if not self.result:
                self.result, self.termination = "*", "aborted"
        self._close()

    def _push(self, m, info):
        self.sans.append(self.board.san(m))
        self.board.push(m)
        self.infos.append(info)
        self.updated = time.time()
        self._check_end()

    def _check_end(self):
        b = self.board
        if b.is_checkmate():
            self._finish("0-1" if b.turn else "1-0", "checkmate")
        elif b.is_stalemate():
            self._finish("1/2-1/2", "stalemate")
        elif b.is_insufficient_material():
            self._finish("1/2-1/2", "insufficient material")
        elif b.halfmove_clock >= 100:
            self._finish("1/2-1/2", "50-move rule")
        elif b.is_repetition(3):
            self._finish("1/2-1/2", "threefold repetition")
        elif b.ply() >= 600:
            self._finish("1/2-1/2", "move limit")

    def _finish(self, result, termination):
        self.result, self.termination = result, termination
        wspec, bspec = botreg.get_spec(self.white), botreg.get_spec(self.black)
        rec = {"id": self.id, "ts": time.time(), "white": self.white, "black": self.black,
               "white_rev": wspec.get("rev"), "black_rev": bspec.get("rev"), "result": result,
               "termination": termination, "plies": self.board.ply(), "opening": None, "book_plies": 0,
               "moves": [m.uci() for m in self.board.move_stack], "pgn": self.pgn()}
        source = "human" if "human" in (self.white, self.black) else "watch"
        if self.board.ply() >= 2:
            arena.log_result(rec, source)
        threading.Thread(target=self._close, daemon=True).start()

    def _close(self):
        for b in self.bots.values():
            try:
                b.close()
            except Exception:
                pass

    def _maybe_bot_turn(self):
        with self.lock:
            if self.result or self.thinking or self.player(self.board.turn) == "human":
                return
            self.thinking = True
        self.thread = threading.Thread(target=self._bot_loop, daemon=True)
        self.thread.start()

    def _bot_loop(self):
        try:
            while not self.stop.is_set():
                with self.lock:
                    if self.result or self.player(self.board.turn) == "human":
                        break
                    color = self.board.turn
                    board = self.board.copy()
                bot = self.bots[color]
                t0 = time.perf_counter()
                try:
                    move = bot.choose_move(board)
                except Exception as e:
                    move, self.error = None, f"{botreg.get_spec(self.player(color))['name']} crashed: {type(e).__name__}: {e}"
                wait = self.delay - (time.perf_counter() - t0)
                if wait > 0:
                    self.stop.wait(wait)
                if self.stop.is_set():
                    break
                with self.lock:
                    if self.result:
                        break
                    if move is None or move not in self.board.legal_moves:
                        self.error = self.error or "bot played an illegal move"
                        self._finish("0-1" if color == chess.WHITE else "1-0", "forfeit")
                        break
                    self._push(move, getattr(bot, "last_info", None))
        finally:
            with self.lock:
                self.thinking = False


def new_game(white, black, delay=0.0):
    g = LiveGame(white, black, delay)
    with _lock:
        _games[g.id] = g
        # forget old finished games
        if len(_games) > 50:
            for gid in sorted(_games, key=lambda k: _games[k].updated)[:10]:
                _games[gid].abort()
                del _games[gid]
    return g


def get(game_id):
    g = _games.get(game_id)
    if g is None:
        raise KeyError("game not found")
    return g
