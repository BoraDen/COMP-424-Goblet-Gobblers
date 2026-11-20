import time

import numpy as np

from agents.agent import Agent
from constants import MAX_PLIES
from experiments.board import line_index, top_pieces, legal_moves, threats
from helpers import Move

WIN = 100_000              
INF = 10 ** 9
EXTRA_FORCING = 4


class Timeout(Exception):
    pass


class AlphaBetaAgent(Agent):
    evaluate = None
    k = 0
    forcing = False
    max_depth = 40
    time_limit = 1.5

    def __init__(self):
        super().__init__()
        self.name = type(self).__name__
        self.calls = 0             
        self.last_value = 0.0      # this is for training data labeling

    def make(self, player, mv):
        size, dest, src = mv
        if src < 0:
            self.reserves[player, size] -= 1
        else:
            self.flat[src, size] = 0
        self.flat[dest, size] = player

    def unmake(self, player, mv):
        size, dest, src = mv
        self.flat[dest, size] = 0
        if src < 0:
            self.reserves[player, size] += 1
        else:
            self.flat[src, size] = player

    def expand(self, player, ply):
        """All legal moves of `player` and the score of the position after each one.

        Returns (moves, scores, final, forcing). final[i] means the game ends after move i, and
        then scores[i] is exact. The opponent's line is checked last so that it wins: lifting a
        piece can uncover it. forcing[i] means move i makes a new threat (3 of our pieces in an
        open line) or removes one of the opponent's; it is None unless self.forcing is set.
        """
        gen = legal_moves(self.board, self.reserves, player)
        if gen is None:
            return [], None, None, None
        size, dest, src = gen
        n = len(size)
        idx = np.arange(n)
        boards = np.repeat(self.flat[None], n, axis=0)
        lift = src >= 0
        boards[idx[lift], src[lift], size[lift]] = 0
        boards[idx, dest, size] = player
        reserves = np.repeat(self.reserves[None], n, axis=0)
        reserves[idx[~lift], player, size[~lift]] -= 1
        boards = boards.reshape(n, 4, 4, 3)

        owners, sizes = top_pieces(boards)
        rows, cols = line_index()
        cells = owners[:, rows, cols]
        my_line = (cells == player).all(axis=2).any(axis=1)
        opp_line = (cells == 3 - player).all(axis=2).any(axis=1)
        forcing = None
        if self.forcing:
            before = top_pieces(self.board[None])[0][:, rows, cols]
            forcing = ((threats(cells, player).sum(axis=1) > threats(before, player).sum())
                       | (threats(cells, 3 - player).sum(axis=1) < threats(before, 3 - player).sum()))
        scores = np.asarray(self.evaluate(boards, reserves, owners, sizes, player), dtype=float)
        if ply + 1 >= MAX_PLIES:
            scores[:] = 0.0                    # draw
            final = np.ones(n, dtype=bool)
        else:
            final = my_line | opp_line
        scores[my_line] = WIN - ply - 1
        scores[opp_line] = -(WIN - ply - 1)
        return list(zip(size.tolist(), dest.tolist(), src.tolist())), scores, final, forcing

    def search(self, depth, alpha, beta, ply, player):
        """Minimax value for `player` to move at `ply`, looking `depth` plies ahead."""
        if time.perf_counter() > self.deadline:
            raise Timeout
        moves, scores, final, forcing = self.expand(player, ply)
        if not moves:                          # no legal move = loss
            return -(WIN - ply)
        order = np.argsort(-scores, kind="stable").tolist()
        scores, final = scores.tolist(), final.tolist()
        if depth == 1:
            return scores[order[0]]
        if self.k:
            keep = order[:self.k]
            if self.forcing:
                forcing = forcing.tolist()
                keep += [i for i in order[self.k:] if forcing[i]][:EXTRA_FORCING]
            order = keep
        best = -INF
        for i in order:
            if final[i]:
                value = scores[i]
            else:
                self.make(player, moves[i])
                value = -self.search(depth - 1, -beta, -alpha, ply + 1, 3 - player)
                self.unmake(player, moves[i])
            best = max(best, value)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    def search_root(self, children, depth, ply, player):
        """Search every root move to `depth`. Returns (best move, value, children sorted)."""
        alpha, best_move, scored = -INF, None, []
        for score, mv, final in children:
            if final:
                value = score
            else:
                self.make(player, mv)
                value = -self.search(depth - 1, -INF, -alpha, ply + 1, 3 - player)
                self.unmake(player, mv)
            scored.append((value, mv, final))
            if value > alpha:
                alpha, best_move = value, mv
        scored.sort(key=lambda c: (c[1] is not best_move, -c[0]))    # best move ordering
        return best_move, alpha, scored

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + self.time_limit
        ply = 2 * self.calls + player - 1      # note: the k-th call is ply 2k + player - 1
        self.calls += 1
        self.board, self.reserves = board.copy(), reserves.copy()   
        self.flat = self.board.reshape(16, 3)

        moves, scores, final, _ = self.expand(player, ply)
        children = sorted(zip(scores.tolist(), moves, final.tolist()), key=lambda c: -c[0])
        best_move, value = children[0][1], children[0][0]
        if not (children[0][2] and value > 0):       
            for depth in range(2, min(self.max_depth, MAX_PLIES - ply) + 1):
                try:
                    best_move, value, children = self.search_root(children, depth, ply, player)
                except Timeout:
                    break
                if abs(value) >= WIN - MAX_PLIES - 1:    # forced win or loss
                    break
        self.last_value = value
        size, dest, src = best_move
        return Move(None if src < 0 else (src // 4, src % 4), (dest // 4, dest % 4), size)
