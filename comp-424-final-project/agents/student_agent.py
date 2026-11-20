"""Student agent: edit ONLY this file."""
import time

import numpy as np

import constants
from agents.agent import Agent
from store import register_agent
from helpers import Move, LINES
from constants import OBSTACLE, MAX_PLIES

TIME_LIMIT = 1.85        
BEAM = 10                 
FORCING_EXTRA = 4        
WIN = 100_000             
     
RESERVE_W = 0.5           
BURIED_W = 1.5  

INF = 10 ** 9
MAX_DEPTH = 40

MISS_W_ME = np.array([0, 60.0, 6.0, 1.0])
MISS_W_OPP = np.array([0, 3000.0, 8.0, 1.2])


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0                 

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + TIME_LIMIT
        ply = 2 * self.calls + player - 1      
        self.calls += 1
        self.board, self.reserves = board.copy(), reserves.copy()
        self.flat = self.board.reshape(16, 3)                       

        moves, scores, final, _ = expand(self.board, self.reserves, player, ply, self.evaluate)
        children = sorted(zip(scores.tolist(), moves, final.tolist()), key=lambda c: -c[0])
        best_mv, value = children[0][1], children[0][0]
        if not (children[0][2] and value > 0):      # immediate win
            for depth in range(2, min(MAX_DEPTH, MAX_PLIES - ply) + 1):
                try:
                    best_mv, value, children = self.search_root(children, depth, ply, player)
                except Timeout:
                    break
                if abs(value) >= WIN - MAX_PLIES - 1:  # forced win or loss found
                    break
        return to_move(best_mv)

    def evaluate(self, boards, reserves, owners, sizes, me):
        """E3: score of each position for `me`.
        Lines I could still complete minus the opponent's, plus reserve material and buried pieces."""
        rows, cols = line_index()
        cells, csize = owners[:, rows, cols], sizes[:, rows, cols]
        opp = 3 - me
        mx_me = biggest_available(owners, sizes, reserves, me)
        mx_opp = biggest_available(owners, sizes, reserves, opp)
        lines = (line_potential(cells, csize, me, mx_me, mx_opp, MISS_W_ME)
                 - line_potential(cells, csize, opp, mx_opp, mx_me, MISS_W_OPP))
        material = RESERVE_W * (reserve_points(reserves, me) - reserve_points(reserves, opp))
        buried = BURIED_W * (buried_count(boards, owners, opp) - buried_count(boards, owners, me))
        return lines + material + buried

    def search(self, depth, alpha, beta, ply, player):
        """Alpha-beta value for `player` to move at `ply`, looking `depth` plies ahead."""
        if time.perf_counter() > self.deadline:
            raise Timeout
        moves, scores, final, forcing = expand(self.board, self.reserves, player, ply, self.evaluate)
        if not moves:                          
            return -(WIN - ply)
        order = np.argsort(-scores, kind="stable").tolist()     
        scores, final, forcing = scores.tolist(), final.tolist(), forcing.tolist()
        if depth == 1:
            return scores[order[0]]
        order = order[:BEAM] + [i for i in order[BEAM:] if forcing[i]][:FORCING_EXTRA]
        best = -INF
        for i in order:
            if final[i]:
                val = scores[i]
            else:
                make_move(self.flat, self.reserves, player, moves[i])
                val = -self.search(depth - 1, -beta, -alpha, ply + 1, 3 - player)
                undo_move(self.flat, self.reserves, player, moves[i])
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def search_root(self, children, depth, ply, player):
        """Search every root move to `depth`. Returns (best move, value, children re-sorted)."""
        alpha, best_mv, scored = -INF, None, []
        for score, mv, final in children:
            if final:
                val = score
            else:
                make_move(self.flat, self.reserves, player, mv)
                val = -self.search(depth - 1, -INF, -alpha, ply + 1, 3 - player)
                undo_move(self.flat, self.reserves, player, mv)
            scored.append((val, mv, final))
            if val > alpha:
                alpha, best_mv = val, mv
        # best move ordering
        scored.sort(key=lambda c: (c[1] is not best_mv, -c[0]))
        return best_mv, alpha, scored



# HELPER FUNCTIONS

_LINE_CACHE = {}


def line_index():
    """Row and column index arrays of every winning line, shape (n_lines, WIN_LENGTH)."""
    k = constants.WIN_LENGTH
    if k not in _LINE_CACHE:
        rows = np.array([[r for r, c in line] for line in LINES[k]])
        cols = np.array([[c for r, c in line] for line in LINES[k]])
        _LINE_CACHE[k] = (rows, cols)
    return _LINE_CACHE[k]


def top_pieces(boards):
    """Batched helpers.top_view: (owners, sizes), each (n, 4, 4)."""
    small, medium, large = boards[..., 0], boards[..., 1], boards[..., 2]
    owners = np.where(large != 0, large, np.where(medium != 0, medium, small))   
    sizes = np.where(large != 0, 2, np.where(medium != 0, 1, np.where(small != 0, 0, -1)))
    sizes[owners == OBSTACLE] = -1
    return owners, sizes


def biggest_available(owners, sizes, reserves, side):
    """Largest piece `side` could still bring to the board (reserve or one of its top pieces), -1 if none."""
    from_reserve = np.where(reserves[:, side, :] > 0, np.arange(3), -1).max(axis=1)
    from_board = np.where(owners == side, sizes, -1).max(axis=(1, 2))
    return np.maximum(from_reserve, from_board)


def line_potential(cells, csize, side, mx_side, mx_other, weights):
    """Sum over lines of how close `side` is to completing them.

    A line counts only if every square not owned by `side` can be filled or covered by its biggest
    available piece. Each own piece the enemy can cover reduces the line's value by 30%."""
    own = cells == side
    fillable = (csize < mx_side[:, None, None]) & (cells != OBSTACLE)
    alive = (own | fillable).all(axis=2)
    missing = cells.shape[2] - own.sum(axis=2)
    weak = (own & (csize < mx_other[:, None, None])).sum(axis=2)
    value = weights[np.minimum(missing, len(weights) - 1)] * 0.7 ** weak
    return np.where(alive, value, 0.0).sum(axis=1)


def reserve_points(reserves, side):
    """Unplaced material of `side`, size-weighted (S=1, M=2, L=3)."""
    return (reserves[:, side, :] * np.array([1.0, 2.0, 3.0])).sum(axis=1)


def buried_count(boards, owners, side):
    """Pieces of `side` that are on the board but covered by a bigger piece."""
    return (boards == side).sum(axis=(1, 2, 3)) - (owners == side).sum(axis=(1, 2))


def threats(cells, side):
    """Per position and line: 3 of side's pieces and no obstacle (one move from complete)."""
    return ((cells == side).sum(axis=2) == 3) & ~(cells == OBSTACLE).any(axis=2)


def legal_moves(board, reserves, player):
    """Legal moves of `player` as three int arrays (size, dest, src). Same move set as
    helpers.get_valid_moves, without Move objects. None if there are no legal moves."""
    owners, sizes = top_pieces(board[None])
    owner, size = owners[0].ravel(), sizes[0].ravel()
    open_for = [(owner != OBSTACLE) & (size < k) for k in range(3)]   # squares a size-k piece may land on
    sizes_out, dests_out, srcs_out = [], [], []
    for k in range(3):
        if reserves[player, k] > 0:
            d = np.flatnonzero(open_for[k])
            sizes_out.append(np.full(len(d), k)); dests_out.append(d); srcs_out.append(np.full(len(d), -1))
    for c in (np.flatnonzero(owner == player) if constants.ALLOW_MOVES else []):
        k = int(size[c])
        d = np.flatnonzero(open_for[k])
        sizes_out.append(np.full(len(d), k)); dests_out.append(d); srcs_out.append(np.full(len(d), c))
    if not sizes_out:
        return None
    return np.concatenate(sizes_out), np.concatenate(dests_out), np.concatenate(srcs_out)


def make_move(flat, reserves, player, mv):
    """Play mv on the (16, 3) board view and the reserves, in place."""
    size, dest, src = mv
    if src < 0:
        reserves[player, size] -= 1
    else:
        flat[src, size] = 0
    flat[dest, size] = player


def undo_move(flat, reserves, player, mv):
    """Take back make_move(flat, reserves, player, mv)."""
    size, dest, src = mv
    flat[dest, size] = 0
    if src < 0:
        reserves[player, size] += 1
    else:
        flat[src, size] = player


def expand(board, reserves, player, ply, evaluate):
    """Every legal move of `player`, with the score of the position each one leads to.

    Returns (moves, scores, final, forcing): moves is a list of (size, dest, src) tuples, the rest
    are numpy arrays aligned with it. final[i] means the game ends after move i and scores[i] is
    exact. forcing[i] means move i makes a threat or removes one of the opponent's. The opponent's
    line is checked last so it overrides ours: lifting a piece can reveal it (uncovering rule).
    """
    gen = legal_moves(board, reserves, player)
    if gen is None:
        return [], None, None, None
    size, dest, src = gen
    n = len(size)
    idx = np.arange(n)
    boards = np.repeat(board.reshape(1, 16, 3), n, axis=0)        # (n, 16, 3)
    lift = src >= 0
    boards[idx[lift], src[lift], size[lift]] = 0
    boards[idx, dest, size] = player
    child_reserves = np.repeat(reserves[None], n, axis=0)
    child_reserves[idx[~lift], player, size[~lift]] -= 1
    boards = boards.reshape(n, 4, 4, 3)

    owners, sizes = top_pieces(boards)
    rows, cols = line_index()
    cells = owners[:, rows, cols]
    opp_wins = (cells == 3 - player).all(axis=2).any(axis=1)
    my_wins = (cells == player).all(axis=2).any(axis=1)
    before = top_pieces(board[None])[0][:, rows, cols]
    forcing = ((threats(cells, player).sum(axis=1) > threats(before, player).sum())
               | (threats(cells, 3 - player).sum(axis=1) < threats(before, 3 - player).sum()))
    scores = np.asarray(evaluate(boards, child_reserves, owners, sizes, player), dtype=float)
    final = np.ones(n, dtype=bool)
    if ply + 1 >= MAX_PLIES:
        scores[:] = 0.0                    
    else:
        final = opp_wins | my_wins
    scores[my_wins] = WIN - ply - 1
    scores[opp_wins] = -(WIN - ply - 1)
    return list(zip(size.tolist(), dest.tolist(), src.tolist())), scores, final, forcing


def to_move(mv):
    """A (size, dest, src) tuple as a helpers.Move."""
    size, dest, src = mv
    return Move(None if src < 0 else (src // 4, src % 4), (dest // 4, dest % 4), size)

class Timeout(Exception):
    pass
