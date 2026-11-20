"""Board helpers shared by the search and the evaluations.

Positions are handled in batches so that all the children of a node can be scored at once:
    boards   (n, 4, 4, 3)  one slot per piece size, 0 empty, 1/2 player, 3 obstacle
    reserves (n, 3, 3)     reserves[i, player, size]
    owners   (n, 4, 4)     owner of each square's top piece (0 empty, 3 obstacle)
    sizes    (n, 4, 4)     size of each square's top piece (-1 if empty or obstacle)
A cell index is row * 4 + col. A move is (size, dest, src) with src = -1 for a placement.
"""
import numpy as np

import constants
from constants import OBSTACLE
from helpers import LINES

_lines = {}


def line_index():
    """Row and column arrays of every winning line, each of shape (n_lines, WIN_LENGTH)."""
    k = constants.WIN_LENGTH
    if k not in _lines:
        rows = np.array([[r for r, c in line] for line in LINES[k]])
        cols = np.array([[c for r, c in line] for line in LINES[k]])
        _lines[k] = (rows, cols)
    return _lines[k]


def top_pieces(boards):
    """Owner and size of the top piece of every square (a batched helpers.top_view)."""
    small, medium, large = boards[..., 0], boards[..., 1], boards[..., 2]
    owners = np.where(large != 0, large, np.where(medium != 0, medium, small))
    sizes = np.where(large != 0, 2, np.where(medium != 0, 1, np.where(small != 0, 0, -1)))
    sizes[owners == OBSTACLE] = -1
    return owners, sizes


def biggest_available(owners, sizes, reserves, side):
    """Largest piece `side` can still use: in its reserve or on top of a square. -1 if none."""
    from_reserve = np.where(reserves[:, side, :] > 0, np.arange(3), -1).max(axis=1)
    from_board = np.where(owners == side, sizes, -1).max(axis=(1, 2))
    return np.maximum(from_reserve, from_board)


def threats(cells, side):
    """For each position and line: 3 of side's top pieces and no obstacle."""
    return ((cells == side).sum(axis=2) == 3) & ~(cells == OBSTACLE).any(axis=2)


def legal_moves(board, reserves, player):
    """Legal moves of `player` in one position, as three int arrays (size, dest, src).
    Same moves as helpers.get_valid_moves. Returns None if there are none."""
    owners, sizes = top_pieces(board[None])
    owner, size = owners[0].ravel(), sizes[0].ravel()
    fits = [(owner != OBSTACLE) & (size < k) for k in range(3)]     # squares that allowed piece of size k
    all_sizes, all_dests, all_srcs = [], [], []
    for k in range(3):
        if reserves[player, k] > 0:
            dests = np.flatnonzero(fits[k])
            all_sizes.append(np.full(len(dests), k))
            all_dests.append(dests)
            all_srcs.append(np.full(len(dests), -1))
    if constants.ALLOW_MOVES:
        for src in np.flatnonzero(owner == player):
            k = int(size[src])
            dests = np.flatnonzero(fits[k])
            all_sizes.append(np.full(len(dests), k))
            all_dests.append(dests)
            all_srcs.append(np.full(len(dests), src))
    if not all_sizes:
        return None
    return np.concatenate(all_sizes), np.concatenate(all_dests), np.concatenate(all_srcs)
