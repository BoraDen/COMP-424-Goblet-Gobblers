"""Evaluation functions E0, E1, E2 and E3.

Arguments are batched as described in board.py.
Sizes in the code are 0, 1, 2 for small, medium, large.
"""
import numpy as np

from constants import OBSTACLE
from experiments.board import line_index, biggest_available

# E2 / E3 line weights, indexed by how many squares of the line are still missing (1, 2, 3).
# The opponent moves next, so its line with one square missing is close to a lost game.
MY_WEIGHTS = np.array([0, 60.0, 6.0, 1.0])
OPPONENT_WEIGHTS = np.array([0, 3000.0, 8.0, 1.2])
WEAK_FACTOR = 0.7          # per piece of mine in the line that the opponent could cover

RESERVE_WEIGHT = 0.5       # E3: per reserve point (small 1, medium 2, large 3)
BURIED_WEIGHT = 1.5        # E3: per buried piece


def line_cells(owners, sizes):
    """Owners and sizes of the top pieces along every line, each of shape (n, lines, 4)."""
    rows, cols = line_index()
    return owners[:, rows, cols], sizes[:, rows, cols]


# E0:

def e0(boards, reserves, owners, sizes, me):
    """E0: 5 per top piece of mine in each line, minus the same for the opponent.
    Lines with the obstacle do not count."""
    cells, _ = line_cells(owners, sizes)
    open_line = ~(cells == OBSTACLE).any(axis=2)
    mine = ((cells == me).sum(axis=2) * open_line).sum(axis=1)
    theirs = ((cells == 3 - me).sum(axis=2) * open_line).sum(axis=1)
    return 5.0 * (mine - theirs)


# E1:

def e1_line_score(cells, csize, side):
    """Sum over lines with none of the other player's top pieces and no obstacle:
    8 ** (pieces - 1) * (1 + 0.1 * size_sum), where size_sum counts small 1, medium 2, large 3."""
    mine = cells == side
    pieces = mine.sum(axis=2)
    size_sum = np.where(mine, csize + 1, 0).sum(axis=2)
    dead = (cells == 3 - side).any(axis=2) | (cells == OBSTACLE).any(axis=2)
    value = np.where(pieces > 0, 8.0 ** (pieces - 1), 0.0) * (1 + 0.1 * size_sum)
    return np.where(dead, 0.0, value).sum(axis=1)


def e1(boards, reserves, owners, sizes, me):
    """E1: lines weighted by the number and size of my pieces in them."""
    cells, csize = line_cells(owners, sizes)
    return e1_line_score(cells, csize, me) - e1_line_score(cells, csize, 3 - me)


# E2:

def line_score(cells, csize, side, side_biggest, other_biggest, weights):
    """Sum of line_value over the lines.

    A line is winnable for `side` if every square it does not own can still be filled or
    covered: not the obstacle, and empty or topped by a piece smaller than side's biggest
    piece. Its value is weights[missing] * 0.7 ** weak, where weak counts side's pieces in
    the line that the other player could cover (smaller than the other player's biggest piece).
    """
    mine = cells == side
    fillable = (cells != OBSTACLE) & (csize < side_biggest[:, None, None])
    winnable = (mine | fillable).all(axis=2)
    missing = cells.shape[2] - mine.sum(axis=2)
    weak = (mine & (csize < other_biggest[:, None, None])).sum(axis=2)
    value = weights[np.minimum(missing, 3)] * WEAK_FACTOR ** weak
    return np.where(winnable, value, 0.0).sum(axis=1)


def e2(boards, reserves, owners, sizes, me):
    """E2: winnable lines, aware of which pieces can still be covered and of whose turn it is."""
    cells, csize = line_cells(owners, sizes)
    opp = 3 - me
    my_biggest = biggest_available(owners, sizes, reserves, me)
    opp_biggest = biggest_available(owners, sizes, reserves, opp)
    return (line_score(cells, csize, me, my_biggest, opp_biggest, MY_WEIGHTS)
            - line_score(cells, csize, opp, opp_biggest, my_biggest, OPPONENT_WEIGHTS))


# E3:

def reserve_points(reserves, side):
    """1 per small, 2 per medium and 3 per large piece still in the reserve."""
    return (reserves[:, side, :] * np.array([1.0, 2.0, 3.0])).sum(axis=1)


def buried(boards, owners, side):
    """Pieces of `side` on the board that are covered by a larger piece."""
    return (boards == side).sum(axis=(1, 2, 3)) - (owners == side).sum(axis=(1, 2))


def e3(boards, reserves, owners, sizes, me):
    """E3: E2 plus reserve pieces (keeps larger pieces for later) and buried pieces."""
    opp = 3 - me
    material = RESERVE_WEIGHT * (reserve_points(reserves, me) - reserve_points(reserves, opp))
    covered = BURIED_WEIGHT * (buried(boards, owners, opp) - buried(boards, owners, me))
    return e2(boards, reserves, owners, sizes, me) + material + covered
