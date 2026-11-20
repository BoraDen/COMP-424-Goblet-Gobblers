"""The 30 board measurements used by the learned evaluations.

For each side (13): winnable lines with 1, 2 and 3 squares missing, the same three counts reduced
by 0.7 per coverable piece, top pieces per size, reserve pieces per size, and buried pieces.
Then each side's biggest available piece and how many of the 4 centre squares each side holds.
Positions are batched as in experiments/board.py; `me` is the player who just moved.
Not allowed under the course rules (no trained models); kept as a record of what was tried.
"""
import numpy as np

from constants import OBSTACLE
from experiments.board import line_index, biggest_available

N_FEATURES = 30


def side_features(boards, reserves, owners, sizes, cells, csize, side, mx_side, mx_other):
    """13 features for one side: lines it can still complete (count and weak-adjusted count for
    1, 2, 3 cells missing), top pieces per size, reserve per size, and its buried pieces."""
    own = cells == side
    fillable = (csize < mx_side[:, None, None]) & (cells != OBSTACLE)
    alive = (own | fillable).all(axis=2)              # every missing cell can be filled or covered
    missing = cells.shape[2] - own.sum(axis=2)
    weak = (own & (csize < mx_other[:, None, None])).sum(axis=2)   # own pieces the enemy can cover
    out = []
    for m in (1, 2, 3):
        chosen = alive & (missing == m)
        out += [chosen.sum(axis=1), (chosen * 0.7 ** weak).sum(axis=1)]
    out += [((owners == side) & (sizes == s)).sum(axis=(1, 2)) for s in range(3)]
    out += [reserves[:, side, s] for s in range(3)]
    out.append((boards == side).sum(axis=(1, 2, 3)) - (owners == side).sum(axis=(1, 2)))
    return out


def features(boards, reserves, owners, sizes, me):
    """Raw feature matrix, shape (n, N_FEATURES): me's 13, opponent's 13, biggest available piece of
    each side, and how many of the 4 central cells each side holds."""
    rows, cols = line_index()
    cells, csize = owners[:, rows, cols], sizes[:, rows, cols]
    opp = 3 - me
    mx_me = biggest_available(owners, sizes, reserves, me)
    mx_opp = biggest_available(owners, sizes, reserves, opp)
    out = side_features(boards, reserves, owners, sizes, cells, csize, me, mx_me, mx_opp)
    out += side_features(boards, reserves, owners, sizes, cells, csize, opp, mx_opp, mx_me)
    centre = owners[:, 1:3, 1:3]
    out += [mx_me, mx_opp, (centre == me).sum(axis=(1, 2)), (centre == opp).sum(axis=(1, 2))]
    return np.stack(out, axis=1).astype(np.float64)
