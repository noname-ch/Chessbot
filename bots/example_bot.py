"""Example custom bot - drop your own .py files into this folder and they show up in the app.

Like RLBot: subclass BaseBot, implement choose_move(board) and return a chess.Move.
The board is a python-chess Board (https://python-chess.readthedocs.io). Save the file,
then reload the app page - your bot appears in every bot dropdown and can be Elo-tested.
"""
import random

import chess

from chesslab import BaseBot

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


class CheckCaptureBot(BaseBot):
    """Mates if it can, otherwise checks, otherwise the biggest capture, otherwise random."""

    name = "Check & Capture (example)"

    def choose_move(self, board: chess.Board) -> chess.Move:
        moves = list(board.legal_moves)
        random.shuffle(moves)

        def score(m):
            s = 0.0
            board.push(m)
            if board.is_checkmate():
                s += 1000
            elif board.is_check():
                s += 0.5
            board.pop()
            victim = board.piece_at(m.to_square)
            if victim:
                s += VALUES[victim.piece_type]
            if board.is_attacked_by(not board.turn, m.to_square):
                s -= VALUES[board.piece_type_at(m.from_square)] * 0.9
            return s

        best = max(moves, key=score)
        self.last_info = {"text": f"picked by simple rules ({score(best):.1f})"}
        return best
