"""MCTS (UCT) for Goblet Gobblers. Positions are judged only by playouts it runs itself (no evaluation).

Shared by mcts_random.py and mcts_rule_based.py, which set two switches:
    rules   playout policy: win if possible, else block an immediate threat, else random (False: random)
    solver  propagate proven wins and losses up the tree (MCTS-Solver)
Time per move: GG_TIME seconds (default 1.85; the recorded MCTS matches used 1.5).
"""
import math
import os
import random
import time

import constants
from agents.agent import Agent
from helpers import Move, LINES
from constants import MAX_PLIES

TIME_LIMIT = float(os.environ.get("GG_TIME", 1.85))
C_UCT = 1.0


# ---------------------------------------------------------------- pure-Python game state
# slots: 48 ints, slots[cell*3 + size] = owner (0 empty, 1/2 player, 3 obstacle); cell = row*4+col.
# res: [None, [s, m, l] of player 1, [s, m, l] of player 2].

def line_cells():
    return [[r * 4 + c for r, c in line] for line in LINES[constants.WIN_LENGTH]]


def tops(slots):
    """(owner, size) of every cell's top piece; (0, -1) if empty."""
    out = []
    for c in range(16):
        b = c * 3
        if slots[b + 2]:
            out.append((slots[b + 2], 2))
        elif slots[b + 1]:
            out.append((slots[b + 1], 1))
        elif slots[b]:
            out.append((slots[b], 0))
        else:
            out.append((0, -1))
    return out


def moves_of(slots, res, p, top):
    """Legal moves of p as (size, dest, src) tuples, src -1 for a placement."""
    out = []
    for k in range(3):
        if res[p][k]:
            out += [(k, d, -1) for d in range(16) if top[d][1] < k and top[d][0] != 3]
    if constants.ALLOW_MOVES:
        for s in range(16):
            o, k = top[s]
            if o == p:
                out += [(k, d, s) for d in range(16) if d != s and top[d][1] < k and top[d][0] != 3]
    return out


def play(slots, res, p, mv):
    k, d, s = mv
    if s < 0:
        res[p][k] -= 1
    else:
        slots[s * 3 + k] = 0
    slots[d * 3 + k] = p


def winner(slots, p, lines):
    """Winner after p moved: the opponent's line counts first (uncovering rule); 0 if none."""
    top = tops(slots)
    mine = False
    for line in lines:
        o = top[line[0]][0]
        if o in (1, 2) and all(top[c][0] == o for c in line):
            if o != p:
                return o
            mine = True
    return p if mine else 0


def threat_cell(top, res, p, lines):
    """A cell where p can place a reserve piece and complete a line, or -1."""
    big = max((k for k in range(3) if res[p][k]), default=-1)
    for line in lines:
        own = [c for c in line if top[c][0] == p]
        if len(own) == len(line) - 1:
            c = next(c for c in line if top[c][0] != p)
            if top[c][0] != 3 and top[c][1] < big:
                return c
    return -1


def rollout_move(slots, res, p, lines, legal, rules):
    if rules:
        top = tops(slots)
        c = threat_cell(top, res, p, lines)                 # win now
        if c < 0:
            c = threat_cell(top, res, 3 - p, lines)         # block the opponent's win
        if c >= 0:
            fit = [m for m in legal if m[1] == c and m[2] < 0]
            if fit:
                return max(fit)                             # biggest piece: hardest to cover
    return random.choice(legal)


def playout(slots, res, p, ply, lines, rules):
    """Random game from here; returns the winner (0 for a draw). p is to move at ply."""
    while ply < MAX_PLIES:
        legal = moves_of(slots, res, p, tops(slots))
        if not legal:
            return 3 - p
        play(slots, res, p, rollout_move(slots, res, p, lines, legal, rules))
        w = winner(slots, p, lines)
        if w:
            return w
        p, ply = 3 - p, ply + 1
    return 0


# ---------------------------------------------------------------- tree

class Node:
    __slots__ = ("mover", "untried", "children", "n", "w", "proven")

    def __init__(self, mover):
        self.mover = mover          # the player who made the move into this node
        self.untried = None         # legal moves not expanded yet (None until first visit)
        self.children = {}
        self.n = 0
        self.w = 0.0                # total reward for `mover`
        self.proven = 0             # +1: mover wins with best play, -1: mover loses


def select(node):
    log_n = math.log(node.n)
    best, best_val = None, -1e9
    for mv, ch in node.children.items():
        if ch.proven == 1:
            return mv, ch
        if ch.proven == -1:
            continue
        val = ch.w / ch.n + C_UCT * math.sqrt(log_n / ch.n)
        if val > best_val:
            best, best_val = (mv, ch), val
    return best if best else next(iter(node.children.items()))


def update_proof(node):
    """MCTS-Solver: a node is lost for its mover if the player to move has a winning child,
    and won for its mover if every child is a win for the player to move's opponent."""
    kids = node.children.values()
    if any(ch.proven == 1 for ch in kids):
        node.proven = -1
    elif not node.untried and kids and all(ch.proven == -1 for ch in kids):
        node.proven = 1


class MCTSAgent(Agent):
    rules = False
    solver = False

    def __init__(self):
        super().__init__()
        self.name = "MCTS"
        self.calls = 0

    def step(self, board, reserves, player, opponent):
        deadline = time.perf_counter() + TIME_LIMIT
        ply = 2 * self.calls + player - 1
        self.calls += 1
        lines = line_cells()
        slots0 = [int(x) for x in board.reshape(48)]
        res0 = [None, [int(x) for x in reserves[1]], [int(x) for x in reserves[2]]]
        legal = moves_of(slots0, res0, player, tops(slots0))

        for mv in legal:                                   # an immediate win needs no search
            s, r = slots0[:], [None, res0[1][:], res0[2][:]]
            play(s, r, player, mv)
            if winner(s, player, lines) == player:
                return self.to_move(mv)

        root = Node(3 - player)
        root.untried = legal[:]
        random.shuffle(root.untried)
        while time.perf_counter() < deadline and root.proven == 0:
            self.iterate(root, slots0, res0, player, ply, lines)
        if not root.children:
            return self.to_move(legal[0])
        wins = [mv for mv, ch in root.children.items() if ch.proven == 1]
        if wins:
            return self.to_move(wins[0])
        ok = {mv: ch for mv, ch in root.children.items() if ch.proven != -1} or root.children
        return self.to_move(max(ok, key=lambda mv: ok[mv].n))

    def iterate(self, root, slots0, res0, player, ply, lines):
        slots, res = slots0[:], [None, res0[1][:], res0[2][:]]
        node, p, path, result = root, player, [root], None
        while True:
            if node.untried is None:                       # first visit: list its moves
                node.untried = moves_of(slots, res, p, tops(slots))
                random.shuffle(node.untried)
                if not node.untried and not node.children:
                    result = 3 - p                         # no legal move: the player to move loses
                    break
            if node.untried:                               # expand one new child
                mv = node.untried.pop()
                play(slots, res, p, mv)
                child = Node(p)
                node.children[mv] = child
                path.append(child)
                w = winner(slots, p, lines)
                if w:
                    child.proven = 1 if (self.solver and w == p) else (-1 if self.solver else 0)
                    result = w
                elif ply + 1 >= MAX_PLIES:
                    result = 0
                else:
                    result = playout(slots, res, 3 - p, ply + 1, lines, self.rules)
                break
            mv, node = select(node)
            play(slots, res, p, mv)
            path.append(node)
            w = winner(slots, p, lines)
            if w or ply + 1 >= MAX_PLIES:
                result = w
                break
            p, ply = 3 - p, ply + 1
        for nd in reversed(path):
            nd.n += 1
            nd.w += 1.0 if result == nd.mover else (0.5 if result == 0 else 0.0)
            if self.solver and nd.children:
                update_proof(nd)

    @staticmethod
    def to_move(mv):
        k, d, s = mv
        return Move(None if s < 0 else (s // 4, s % 4), (d // 4, d % 4), k)
