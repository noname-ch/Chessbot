"""Tapered piece-square-table evaluation.

The evaluation is linear in 768 weights (6 piece types x 64 squares x {middlegame, endgame}),
which is what makes it trainable from game results (Texel tuning, see training.py).
"""
import chess
import numpy as np

P, N, B, R, Q, K = chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING


def _tbl(rows):
    """Tables are written rank 8 first (as you'd see the board); convert to a1=0 indexing."""
    out = [0] * 64
    for i, v in enumerate(rows):
        out[(7 - i // 8) * 8 + i % 8] = v
    return out


PST_MG = {
    P: _tbl([0, 0, 0, 0, 0, 0, 0, 0,
             50, 50, 50, 50, 50, 50, 50, 50,
             10, 10, 20, 30, 30, 20, 10, 10,
             5, 5, 10, 25, 25, 10, 5, 5,
             0, 0, 0, 20, 20, 0, 0, 0,
             5, -5, -10, 0, 0, -10, -5, 5,
             5, 10, 10, -20, -20, 10, 10, 5,
             0, 0, 0, 0, 0, 0, 0, 0]),
    N: _tbl([-50, -40, -30, -30, -30, -30, -40, -50,
             -40, -20, 0, 0, 0, 0, -20, -40,
             -30, 0, 10, 15, 15, 10, 0, -30,
             -30, 5, 15, 20, 20, 15, 5, -30,
             -30, 0, 15, 20, 20, 15, 0, -30,
             -30, 5, 10, 15, 15, 10, 5, -30,
             -40, -20, 0, 5, 5, 0, -20, -40,
             -50, -40, -30, -30, -30, -30, -40, -50]),
    B: _tbl([-20, -10, -10, -10, -10, -10, -10, -20,
             -10, 0, 0, 0, 0, 0, 0, -10,
             -10, 0, 5, 10, 10, 5, 0, -10,
             -10, 5, 5, 10, 10, 5, 5, -10,
             -10, 0, 10, 10, 10, 10, 0, -10,
             -10, 10, 10, 10, 10, 10, 10, -10,
             -10, 5, 0, 0, 0, 0, 5, -10,
             -20, -10, -10, -10, -10, -10, -10, -20]),
    R: _tbl([0, 0, 0, 0, 0, 0, 0, 0,
             5, 10, 10, 10, 10, 10, 10, 5,
             -5, 0, 0, 0, 0, 0, 0, -5,
             -5, 0, 0, 0, 0, 0, 0, -5,
             -5, 0, 0, 0, 0, 0, 0, -5,
             -5, 0, 0, 0, 0, 0, 0, -5,
             -5, 0, 0, 0, 0, 0, 0, -5,
             0, 0, 0, 5, 5, 0, 0, 0]),
    Q: _tbl([-20, -10, -10, -5, -5, -10, -10, -20,
             -10, 0, 0, 0, 0, 0, 0, -10,
             -10, 0, 5, 5, 5, 5, 0, -10,
             -5, 0, 5, 5, 5, 5, 0, -5,
             0, 0, 5, 5, 5, 5, 0, -5,
             -10, 5, 5, 5, 5, 5, 0, -10,
             -10, 0, 5, 0, 0, 0, 0, -10,
             -20, -10, -10, -5, -5, -10, -10, -20]),
    K: _tbl([-30, -40, -40, -50, -50, -40, -40, -30,
             -30, -40, -40, -50, -50, -40, -40, -30,
             -30, -40, -40, -50, -50, -40, -40, -30,
             -30, -40, -40, -50, -50, -40, -40, -30,
             -20, -30, -30, -40, -40, -30, -30, -20,
             -10, -20, -20, -20, -20, -20, -20, -10,
             20, 20, 0, 0, 0, 0, 20, 20,
             20, 30, 10, 0, 0, 10, 30, 20]),
}
PST_EG = dict(PST_MG)
PST_EG[P] = _tbl([0] * 8 + [90] * 8 + [60] * 8 + [35] * 8 + [20] * 8 + [10] * 8 + [0] * 8 + [0] * 8)
PST_EG[K] = _tbl([-50, -40, -30, -20, -20, -30, -40, -50,
                  -30, -20, -10, 0, 0, -10, -20, -30,
                  -30, -10, 20, 30, 30, 20, -10, -30,
                  -30, -10, 30, 40, 40, 30, -10, -30,
                  -30, -10, 30, 40, 40, 30, -10, -30,
                  -30, -10, 20, 30, 30, 20, -10, -30,
                  -30, -30, 0, 0, 0, 0, -30, -30,
                  -50, -30, -30, -30, -30, -30, -30, -50])

MAT_MG = {P: 100, N: 320, B: 330, R: 500, Q: 900, K: 0}
MAT_EG = {P: 120, N: 300, B: 320, R: 530, Q: 950, K: 0}
PHASE = {P: 0, N: 1, B: 1, R: 2, Q: 4, K: 0}
SIMPLE_VALUE = {P: 1, N: 3, B: 3, R: 5, Q: 9, K: 0}
NUM_WEIGHTS = 768


def _center_dist(sq):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(3 - f, f - 4) + max(3 - r, r - 4)


CENTER_DIST = [_center_dist(s) for s in range(64)]


def default_weights(use_pst=True) -> np.ndarray:
    w = np.zeros(NUM_WEIGHTS)
    for pt in range(1, 7):
        for sq in range(64):
            w[(pt - 1) * 64 + sq] = MAT_MG[pt] + (PST_MG[pt][sq] if use_pst else 0)
            w[384 + (pt - 1) * 64 + sq] = MAT_EG[pt] + (PST_EG[pt][sq] if use_pst else 0)
    return w


class Evaluator:
    """Static evaluation in centipawns from the side to move's point of view."""

    def __init__(self, weights=None, mopup=True):
        w = default_weights() if weights is None else np.asarray(weights, dtype=float)
        self.weights = w
        self.mopup = mopup
        mg = np.rint(w[:384]).astype(int).reshape(6, 64)
        eg = np.rint(w[384:]).astype(int).reshape(6, 64)
        self.wmg = [None] + [mg[pt].tolist() for pt in range(6)]
        self.weg = [None] + [eg[pt].tolist() for pt in range(6)]
        self.bmg = [None] + [[int(mg[pt][sq ^ 56]) for sq in range(64)] for pt in range(6)]
        self.beg = [None] + [[int(eg[pt][sq ^ 56]) for sq in range(64)] for pt in range(6)]

    def evaluate(self, board: chess.Board) -> int:
        mg = eg = phase = wmat = bmat = 0
        wmg, weg, bmg, beg = self.wmg, self.weg, self.bmg, self.beg
        for sq, piece in board.piece_map().items():
            pt = piece.piece_type
            if piece.color:
                mg += wmg[pt][sq]
                eg += weg[pt][sq]
                wmat += SIMPLE_VALUE[pt]
            else:
                mg -= bmg[pt][sq]
                eg -= beg[pt][sq]
                bmat += SIMPLE_VALUE[pt]
            phase += PHASE[pt]
        if phase > 24:
            phase = 24
        score = (mg * phase + eg * (24 - phase)) // 24
        if self.mopup and phase <= 8:
            diff = wmat - bmat
            if diff >= 4 or diff <= -4:
                winner = diff > 0
                wk, lk = board.king(winner), board.king(not winner)
                if wk is not None and lk is not None:
                    dist = abs(chess.square_file(wk) - chess.square_file(lk)) + abs(chess.square_rank(wk) - chess.square_rank(lk))
                    bonus = 10 * CENTER_DIST[lk] + 4 * (14 - dist)
                    score += bonus if winner else -bonus
        return score if board.turn else -score


def texel_features(board: chess.Board):
    """Sparse feature vector (indices, values) such that eval_white = w[idx] . values."""
    pm = board.piece_map()
    phase = min(24, sum(PHASE[p.piece_type] for p in pm.values())) / 24.0
    idx, val = [], []
    for sq, p in pm.items():
        if p.color:
            base, sign = (p.piece_type - 1) * 64 + sq, 1.0
        else:
            base, sign = (p.piece_type - 1) * 64 + (sq ^ 56), -1.0
        idx.append(base)
        val.append(sign * phase)
        idx.append(384 + base)
        val.append(sign * (1.0 - phase))
    return idx, val
