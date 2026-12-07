"""Expose any lab bot as a UCI engine (use it in Cute Chess, En Croissant, lichess-bot, ...)."""
import sys

import chess

from . import bots as botreg


def run(bot_id):
    spec = botreg.get_spec(bot_id)
    bot = botreg.load_bot(bot_id)
    board = chess.Board()
    out = sys.stdout

    def send(s):
        out.write(s + "\n")
        out.flush()

    for line in sys.stdin:
        parts = line.strip().split()
        if not parts:
            continue
        cmd = parts[0]
        if cmd == "uci":
            send(f"id name {spec['name']} (ChessBot Lab)")
            send("id author ChessBot Lab")
            send("uciok")
        elif cmd == "isready":
            send("readyok")
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            i = 1
            if parts[1] == "startpos":
                board = chess.Board()
                i = 2
            elif parts[1] == "fen":
                fen_end = parts.index("moves") if "moves" in parts else len(parts)
                board = chess.Board(" ".join(parts[2:fen_end]))
                i = fen_end
            if i < len(parts) and parts[i] == "moves":
                for u in parts[i + 1:]:
                    board.push_uci(u)
        elif cmd == "go":
            move = bot.choose_move(board.copy())
            info = getattr(bot, "last_info", None) or {}
            if "eval" in info:
                send(f"info score cp {info['eval']}")
            send(f"bestmove {move.uci()}")
        elif cmd == "quit":
            break
    bot.close()
