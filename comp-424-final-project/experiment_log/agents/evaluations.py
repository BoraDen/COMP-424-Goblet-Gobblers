"""Evaluation functions of the report's alpha-beta agents (Section 3.1).

    ab1  AB-1  line values 1 / 10 / 100, halved per coverable piece, opponent three x10, plus free material
    ab2  AB-2  5 points per top piece for every obstacle-free line through its square
    ab3  AB-3  n squared per open line
    ab4  AB-4  Section 2.4's features with the weights from the first (uncorrected) self-play games
    ab5  AB-5  Section 2.4's features with the weights of Table 1 (corrected self-play games)

Every score is from the side of `me`, the player who just moved. Arguments are batched as described
in board.py; sizes are 0, 1, 2 for small, medium, large.
"""
import functools

import numpy as np

from constants import OBSTACLE
from experiment_log.agents.board import line_index, biggest_available


def line_cells(owners, sizes):
    """Owners and sizes of the top pieces along every line, each of shape (n, lines, 4)."""
    rows, cols = line_index()
    return owners[:, rows, cols], sizes[:, rows, cols]


def reserve_points(reserves, side):
    """1 per small, 2 per medium and 3 per large piece still in the reserve."""
    return (reserves[:, side, :] * np.array([1.0, 2.0, 3.0])).sum(axis=1)


def buried(boards, owners, side):
    """Pieces of `side` on the board that are covered by a larger piece."""
    return (boards == side).sum(axis=(1, 2, 3)) - (owners == side).sum(axis=(1, 2))


# AB-1

def ab1_lines(cells, csize, side, side_biggest, other_biggest, three_factor):
    """Sum over the lines `side` can still complete (every square is side's, or empty, or topped by a
    piece smaller than side's biggest usable piece; no obstacle): 10 ** (pieces - 1), halved for each
    of side's pieces in the line that the other player could cover, times three_factor for a three."""
    mine = cells == side
    takeable = (cells != OBSTACLE) & (csize < side_biggest[:, None, None])
    live = (mine | takeable).all(axis=2)
    n = mine.sum(axis=2)
    coverable = (mine & (csize < other_biggest[:, None, None])).sum(axis=2)
    value = np.where(n > 0, 10.0 ** (n - 1), 0.0) * 0.5 ** coverable
    value = np.where(n == 3, value * three_factor, value)
    return np.where(live, value, 0.0).sum(axis=1)


def free_material(reserves, owners, sizes, side):
    """Size points (small 1, medium 2, large 3) of side's pieces in the reserve or on top of a square."""
    return reserve_points(reserves, side) + np.where(owners == side, sizes + 1, 0).sum(axis=(1, 2))


def ab1(boards, reserves, owners, sizes, me):
    cells, csize = line_cells(owners, sizes)
    opp = 3 - me
    my_big = biggest_available(owners, sizes, reserves, me)
    opp_big = biggest_available(owners, sizes, reserves, opp)
    return (ab1_lines(cells, csize, me, my_big, opp_big, 1.0)
            - ab1_lines(cells, csize, opp, opp_big, my_big, 10.0)        # the opponent moves next
            + free_material(reserves, owners, sizes, me) - free_material(reserves, owners, sizes, opp))


# AB-2

def ab2(boards, reserves, owners, sizes, me):
    cells, _ = line_cells(owners, sizes)
    open_line = ~(cells == OBSTACLE).any(axis=2)
    mine = ((cells == me).sum(axis=2) * open_line).sum(axis=1)
    theirs = ((cells == 3 - me).sum(axis=2) * open_line).sum(axis=1)
    return 5.0 * (mine - theirs)


# AB-3 (an open line for a side has no obstacle and none of the other side's top pieces)

def ab3_side(cells, side):
    is_open = ~((cells == OBSTACLE) | (cells == 3 - side)).any(axis=2)
    return (is_open * (cells == side).sum(axis=2) ** 2).sum(axis=1)


def ab3(boards, reserves, owners, sizes, me):
    cells, _ = line_cells(owners, sizes)
    return (ab3_side(cells, me) - ab3_side(cells, 3 - me)).astype(float)


# AB-4 and AB-5: Section 2.4, equations (1) and (2)

# Per side: three, two, one, corner, centre, buried piece, large in reserve.
AB4_WEIGHTS = (60, 25, 10, 10, 9, -12, -10)     # gaps from the first self-play games (before the MCTS fix)
AB5_WEIGHTS = (13, 3, -1, 3, 2, -10, -8)        # Table 1: gaps from the 2,000 corrected games, draws = 0.5


def live_pieces(cells, csize, side, side_biggest):
    """Per line: side's top pieces in it if side can still complete it, else 0."""
    mine = cells == side
    takeable = (cells != OBSTACLE) & (csize < side_biggest[:, None, None])
    return np.where((mine | takeable).all(axis=2), mine.sum(axis=2), 0)


def side_score(boards, reserves, owners, n, side, w):
    """side(x) of equation (1)."""
    corners = owners[:, [0, 0, 3, 3], [0, 3, 0, 3]] == side
    centre = owners[:, 1:3, 1:3] == side
    return (w[0] * (n == 3).sum(axis=1) + w[1] * (n == 2).sum(axis=1) + w[2] * (n == 1).sum(axis=1)
            + w[3] * corners.sum(axis=1) + w[4] * centre.sum(axis=(1, 2))
            + w[5] * buried(boards, owners, side) + w[6] * reserves[:, side, 2])


@functools.cache
def line_through_cell():
    """Matrix of shape (lines, 16): 1 where the line goes through the cell."""
    rows, cols = line_index()
    through = np.zeros((rows.shape[0], 16))
    through[np.arange(rows.shape[0])[:, None], rows * 4 + cols] = 1
    return through


def strong_threes(owners, sizes, reserves, n, side, side_biggest):
    """S(x): every three of x if x can use a large piece and the other player has none in reserve,
    plus every pair of x's threes that cross on x's large piece."""
    threes_now = (n == 3).astype(float)
    no_block = (side_biggest == 2) & (reserves[:, 3 - side, 2] == 0)
    k = threes_now @ line_through_cell()                                 # x's threes through each cell
    my_large = ((owners == side) & (sizes == 2)).reshape(-1, 16)
    return no_block * threes_now.sum(axis=1) + (my_large * k * (k - 1) / 2).sum(axis=1)


def equation_2(boards, reserves, owners, sizes, me, w, strong):
    """E(m, o) = side(m) - side(o) - 1000 T(o) + strong * S(m)."""
    cells, csize = line_cells(owners, sizes)
    opp = 3 - me
    my_big = biggest_available(owners, sizes, reserves, me)
    opp_big = biggest_available(owners, sizes, reserves, opp)
    n_me, n_opp = live_pieces(cells, csize, me, my_big), live_pieces(cells, csize, opp, opp_big)
    return (side_score(boards, reserves, owners, n_me, me, w) - side_score(boards, reserves, owners, n_opp, opp, w)
            - 1000 * (n_opp == 3).sum(axis=1)
            + strong * strong_threes(owners, sizes, reserves, n_me, me, my_big))


def ab4(boards, reserves, owners, sizes, me):
    return equation_2(boards, reserves, owners, sizes, me, AB4_WEIGHTS, 60)


def ab5(boards, reserves, owners, sizes, me):
    return equation_2(boards, reserves, owners, sizes, me, AB5_WEIGHTS, 32)

