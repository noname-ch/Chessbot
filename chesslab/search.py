"""Alpha-beta search: iterative deepening, quiescence, transposition table, killer/history ordering.

`Searcher.search` also returns a score for every root move (exact for moves within `margin`
of the best), which bots use to play "human-like" moves instead of always the top one.
"""
import time
from collections import Counter
from dataclasses import dataclass, field

import chess

INF = 10 ** 9
MATE = 100_000
MATE_BOUND = MATE - 1000
VICTIM = [0, 100, 320, 330, 500, 900, 0]
EXACT, LOWER, UPPER = 0, 1, 2


class Timeout(Exception):
    pass


@dataclass
class SearchResult:
    move: chess.Move | None
    score: int
    depth: int
    nodes: int
    scores: dict = field(default_factory=dict)  # move -> score (side to move POV)
    elapsed: float = 0.0
    failed_low: set = field(default_factory=set)  # moves whose score is only an upper bound
    margin: int = 0


def score_to_text(score: int) -> str:
    if score >= MATE_BOUND:
        return f"#{(MATE - score + 1) // 2}"
    if score <= -MATE_BOUND:
        return f"#-{(MATE + score + 1) // 2}"
    return f"{score / 100:+.2f}"


class Searcher:
    def __init__(self, evaluator, max_depth=3, time_limit=1.0, qsearch=True, q_depth=8):
        self.ev = evaluator
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.qsearch = qsearch
        self.q_depth = q_depth
        self.tt = {}
        self.history = {}

    # ------------------------------------------------------------------ public
    def search(self, board: chess.Board, margin: int = 0, prior: dict | None = None) -> SearchResult:
        start = time.perf_counter()
        self.deadline = start + self.time_limit
        self.can_stop = False
        self.nodes = 0
        self.killers = [[None, None] for _ in range(128)]
        if len(self.tt) > 400_000:
            self.tt.clear()

        b = board.copy()
        # positions seen earlier in the game -> repetition draws inside the search
        rep = Counter()
        hist = board.copy()
        while hist.move_stack:
            hist.pop()
            rep[hist._transposition_key()] += 1
        rep[b._transposition_key()] += 1
        self.rep = rep
        self.board = b

        moves = list(b.legal_moves)
        if not moves:
            return SearchResult(None, 0, 0, 0)
        if len(moves) == 1:
            return SearchResult(moves[0], 0, 0, 0, {moves[0]: 0}, time.perf_counter() - start)

        if prior:
            order = sorted(moves, key=lambda m: -prior.get(m, 0.0))
        else:
            order = self._order(moves, None, 0)

        result = None
        for depth in range(1, max(1, self.max_depth) + 1):
            self.can_stop = depth > 1
            try:
                scores, best, best_move, failed = {}, -INF, None, set()
                for m in order:
                    a = -INF if best == -INF else best - margin
                    b.push(m)
                    s = -self._negamax(depth - 1, -INF, -a, 1)
                    b.pop()
                    if best != -INF and s <= a:
                        s = min(s, a - 1)  # fail-low: only an upper bound, must not tie the best move
                        failed.add(m)
                    scores[m] = s
                    if s > best:
                        best, best_move = s, m
                failed = {m for m in failed if scores[m] <= best - margin}
                result = SearchResult(best_move, best, depth, self.nodes, scores, failed_low=failed, margin=margin)
                order = sorted(moves, key=lambda m: -scores[m])
                if abs(best) >= MATE_BOUND:
                    break
            except Timeout:
                break
            if time.perf_counter() > start + self.time_limit * 0.55:
                break  # next iteration would very likely not finish
        if result is None:
            result = SearchResult(order[0], 0, 0, self.nodes, {m: 0 for m in moves})
        result.nodes = self.nodes
        result.elapsed = time.perf_counter() - start
        return result

    # ----------------------------------------------------------------- helpers
    def _check_time(self):
        if self.can_stop and time.perf_counter() > self.deadline:
            raise Timeout

    def _order(self, moves, tt_move, ply):
        b = self.board
        killers = self.killers[ply] if ply < 128 else (None, None)
        hist = self.history

        def key(m):
            if m == tt_move:
                return -10_000_000
            victim = b.piece_type_at(m.to_square)
            if victim or b.is_en_passant(m):
                return -(1_000_000 + VICTIM[victim or 1] * 10 - b.piece_type_at(m.from_square))
            if m.promotion:
                return -900_000
            if m == killers[0] or m == killers[1]:
                return -800_000
            return -hist.get((m.from_square, m.to_square), 0)

        return sorted(moves, key=key)

    def _negamax(self, depth, alpha, beta, ply):
        b = self.board
        self.nodes += 1
        if not self.nodes & 1023:
            self._check_time()
        key = b._transposition_key()
        if self.rep.get(key, 0) > 0 or b.halfmove_clock >= 100:
            return 0
        in_check = b.is_check()
        if in_check and ply < 40:
            depth += 1
        if depth <= 0:
            return self._quiesce(alpha, beta, ply, 0) if self.qsearch else self.ev.evaluate(b)

        tt_move = None
        entry = self.tt.get(key)
        if entry is not None:
            e_depth, e_score, e_flag, tt_move = entry
            if e_depth >= depth:
                if e_score >= MATE_BOUND:
                    e_score -= ply
                elif e_score <= -MATE_BOUND:
                    e_score += ply
                if e_flag == EXACT:
                    return e_score
                if e_flag == LOWER and e_score >= beta:
                    return e_score
                if e_flag == UPPER and e_score <= alpha:
                    return e_score

        moves = list(b.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0
        if len(b.piece_map()) <= 4 and b.is_insufficient_material():
            return 0

        orig_alpha = alpha
        best, best_move = -INF, None
        self.rep[key] = self.rep.get(key, 0) + 1
        for m in self._order(moves, tt_move, ply):
            b.push(m)
            s = -self._negamax(depth - 1, -beta, -alpha, ply + 1)
            b.pop()
            if s > best:
                best, best_move = s, m
                if s > alpha:
                    alpha = s
                    if alpha >= beta:
                        if not b.is_capture(m) and ply < 128:
                            k = self.killers[ply]
                            if k[0] != m:
                                k[1], k[0] = k[0], m
                            hk = (m.from_square, m.to_square)
                            self.history[hk] = self.history.get(hk, 0) + depth * depth
                        break
        self.rep[key] -= 1

        flag = EXACT if orig_alpha < best < beta else (LOWER if best >= beta else UPPER)
        stored = best + ply if best >= MATE_BOUND else (best - ply if best <= -MATE_BOUND else best)
        self.tt[key] = (depth, stored, flag, best_move)
        return best

    def _quiesce(self, alpha, beta, ply, qd):
        b = self.board
        self.nodes += 1
        if not self.nodes & 1023:
            self._check_time()
        if b.is_check() and qd < 3:
            moves = list(b.legal_moves)
            if not moves:
                return -MATE + ply
            best = -INF
            for m in moves:
                b.push(m)
                s = -self._quiesce(-beta, -alpha, ply + 1, qd + 1)
                b.pop()
                if s > best:
                    best = s
                    if s > alpha:
                        alpha = s
                        if alpha >= beta:
                            break
            return best

        stand = self.ev.evaluate(b)
        if stand >= beta or qd >= self.q_depth:
            return stand
        if stand > alpha:
            alpha = stand
        caps = []
        for m in b.generate_legal_captures():
            victim = b.piece_type_at(m.to_square) or chess.PAWN
            gain = VICTIM[victim] + (800 if m.promotion == chess.QUEEN else 0)
            if stand + gain + 200 < alpha:
                continue  # delta pruning
            caps.append((gain * 10 - b.piece_type_at(m.from_square), m))
        caps.sort(key=lambda t: -t[0])
        for _, m in caps:
            b.push(m)
            s = -self._quiesce(-beta, -alpha, ply + 1, qd + 1)
            b.pop()
            if s >= beta:
                return s
            if s > alpha:
                alpha = s
        return alpha
