"""Imitation-learned move policy ("style").

For every legal move we extract a sparse feature vector (piece moved, captures, checks, safety
of the destination square, development, piece-to-square, ...). A conditional-logit model
P(move | position) = softmax(w . f(move)) is trained to predict the moves a player actually
made in their games. Bots blend this prior with search so they play *like* that player.
"""
import chess
import numpy as np

VAL = [0, 1, 3, 3, 5, 9, 0]
CORE = [
    "pawn", "knight", "bishop", "rook", "queen", "king",
    "capture", "capture_value", "capture_net", "check", "castle", "promo_queen", "underpromo",
    "to_attacked", "to_hanging", "to_pawn_attacked", "from_attacked", "escape_hanging",
    "hang_value", "captures_undefended", "king_walk", "pawn_double", "pawn_7th",
    "develop_minor", "retreat_back_rank", "forward", "centralize", "recapture",
    "same_piece_again", "toward_enemy_king", "rook_open_file", "pawn_shield_break",
]
NCORE = len(CORE)
SQ_OFFSET = 2 * NCORE          # core features are split by game phase (opening / endgame)
NUM_FEATURES = SQ_OFFSET + 384  # + piece-type x relative destination square


def _cdist(sq):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    return max(3 - f, f - 4) + max(3 - r, r - 4)


CD = [_cdist(s) for s in range(64)]
PHASE_W = [0, 0, 1, 1, 2, 4, 0]


def _attack_mask(board, color):
    m = 0
    for sq in chess.scan_forward(board.occupied_co[color]):
        m |= board.attacks_mask(sq)
    return m


def position_context(board: chess.Board):
    us = board.turn
    them = not us
    phase = 0
    for sq in chess.scan_forward(board.occupied):
        phase += PHASE_W[board.piece_type_at(sq)]
    pawn_att = 0
    for sq in chess.scan_forward(board.pieces_mask(chess.PAWN, them)):
        pawn_att |= chess.BB_PAWN_ATTACKS[them][sq]
    last = board.peek() if board.move_stack else None
    prev_own = board.move_stack[-2] if len(board.move_stack) >= 2 else None
    return {
        "us": us,
        "phase": min(phase, 24) / 24.0,
        "them_att": _attack_mask(board, them),
        "us_att": _attack_mask(board, us),
        "pawn_att": pawn_att,
        "last_to": last.to_square if last else -1,
        "prev_own_to": prev_own.to_square if prev_own else -1,
        "eking": board.king(them),
        "uking": board.king(us),
    }


def move_features(board: chess.Board, m: chess.Move, ctx):
    us = ctx["us"]
    them = not us
    fr, to = m.from_square, m.to_square
    pt = board.piece_type_at(fr)
    rel = (lambda s: s) if us else (lambda s: s ^ 56)
    rfr, rto = rel(fr), rel(to)
    to_bb, fr_bb = 1 << to, 1 << fr
    f = {}

    f[pt - 1] = 1.0
    victim = board.piece_type_at(to)
    if board.is_en_passant(m):
        victim = chess.PAWN
    to_att = bool(ctx["them_att"] & to_bb)
    defended = bool(board.attackers_mask(us, to) & ~fr_bb)
    if victim:
        f[6] = 1.0
        f[7] = VAL[victim] / 9
        f[8] = (VAL[victim] - (VAL[pt] if to_att else 0)) / 9
        if not board.attackers_mask(them, to):
            f[19] = 1.0
    if board.gives_check(m):
        f[9] = 1.0
    if board.is_castling(m):
        f[10] = 1.0
    if m.promotion:
        f[11 if m.promotion == chess.QUEEN else 12] = 1.0
    if to_att:
        f[13] = 1.0
        if not defended:
            f[14] = 1.0
            f[18] = VAL[pt] / 9
    if pt != chess.PAWN and ctx["pawn_att"] & to_bb:
        f[15] = 1.0
    if ctx["them_att"] & fr_bb:
        f[16] = 1.0
        if not ctx["us_att"] & fr_bb:
            f[17] = 1.0
    if pt == chess.KING and not board.is_castling(m):
        f[20] = 1.0
    if pt == chess.PAWN:
        if abs(to - fr) == 16:
            f[21] = 1.0
        if chess.square_rank(rto) == 6:
            f[22] = 1.0
    if pt in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(rfr) == 0:
        f[23] = 1.0
    if pt != chess.PAWN and chess.square_rank(rto) == 0 and chess.square_rank(rfr) > 0:
        f[24] = 1.0
    f[25] = (chess.square_rank(rto) - chess.square_rank(rfr)) / 7
    f[26] = (CD[fr] - CD[to]) / 6
    if to == ctx["last_to"]:
        f[27] = 1.0
    if fr == ctx["prev_own_to"]:
        f[28] = 1.0
    ek = ctx["eking"]
    if ek is not None:
        f[29] = (chess.square_distance(fr, ek) - chess.square_distance(to, ek)) / 7
    if pt == chess.ROOK and not (board.pawns & chess.BB_FILES[chess.square_file(to)]):
        f[30] = 1.0
    uk = ctx["uking"]
    if pt == chess.PAWN and uk is not None and chess.square_rank(rel(uk)) == 0 \
            and abs(chess.square_file(fr) - chess.square_file(uk)) <= 1:
        f[31] = 1.0

    ph = ctx["phase"]
    idx, val = [], []
    for i, v in f.items():
        if v:
            idx.append(i)
            val.append(v * ph)
            idx.append(NCORE + i)
            val.append(v * (1.0 - ph))
    idx.append(SQ_OFFSET + (pt - 1) * 64 + rto)
    val.append(1.0)
    return idx, val


class Policy:
    def __init__(self, weights):
        self.w = np.asarray(weights, dtype=np.float64)

    def logits(self, board: chess.Board, moves=None):
        moves = list(board.legal_moves) if moves is None else moves
        ctx = position_context(board)
        w = self.w
        out = []
        for m in moves:
            idx, val = move_features(board, m, ctx)
            out.append(float(np.dot(w[idx], val)))
        return moves, np.array(out)

    def probs(self, board: chess.Board) -> dict:
        moves, z = self.logits(board)
        if not moves:
            return {}
        z = z - z.max()
        e = np.exp(z)
        e /= e.sum()
        return dict(zip(moves, e.tolist()))

    def top_features(self, n=8):
        """Human-readable summary of what the model learned (strongest core weights)."""
        out = []
        for i, name in enumerate(CORE):
            avg = (self.w[i] + self.w[NCORE + i]) / 2
            out.append((name, round(float(avg), 3)))
        out.sort(key=lambda t: -abs(t[1]))
        return out[:n]
