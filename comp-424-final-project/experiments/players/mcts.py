"""Basic Monte Carlo tree search (UCT) with random playouts.

Positions are judged only by playing random games to the end from them (no evaluation function).
Each iteration: walk down the tree picking the move with the best UCT score, add one new move,
play a random game from there, and add the result to every move on the path. After the time is
up, play the root move that was visited most often. An immediate win is played without searching.

Written in plain Python (no numpy) because playouts handle one position at a time.
"""
import math
import random
import time

import constants
from agents.agent import Agent
from constants import MAX_PLIES
from helpers import Move, LINES
from store import register_agent

TIME_LIMIT = 1.85
EXPLORATION = 1.0          



def line_cells():
    return [[r * 4 + c for r, c in line] for line in LINES[constants.WIN_LENGTH]]


def tops(slots):
    """(owner, size) of every square's top piece, (0, -1) if empty."""
    out = []
    for cell in range(16):
        b = cell * 3
        if slots[b + 2]:
            out.append((slots[b + 2], 2))
        elif slots[b + 1]:
            out.append((slots[b + 1], 1))
        elif slots[b]:
            out.append((slots[b], 0))
        else:
            out.append((0, -1))
    return out


def legal_moves(slots, res, player):
    """Legal moves of player as (size, dest, src) tuples, src = -1 for a placement."""
    top = tops(slots)
    moves = []
    for k in range(3):
        if res[player][k]:
            moves += [(k, d, -1) for d in range(16) if top[d][1] < k and top[d][0] != 3]
    if constants.ALLOW_MOVES:
        for s in range(16):
            owner, k = top[s]
            if owner == player:
                moves += [(k, d, s) for d in range(16) if d != s and top[d][1] < k and top[d][0] != 3]
    return moves


def play(slots, res, player, move):
    size, dest, src = move
    if src < 0:
        res[player][size] -= 1
    else:
        slots[src * 3 + size] = 0
    slots[dest * 3 + size] = player


def winner(slots, mover, lines):
    """Winner right after `mover` moved, 0 if none. The opponent's line counts first (uncovering rule)."""
    top = tops(slots)
    mover_has_line = False
    for line in lines:
        owner = top[line[0]][0]
        if owner in (1, 2) and all(top[c][0] == owner for c in line):
            if owner != mover:
                return owner
            mover_has_line = True
    return mover if mover_has_line else 0


def random_game(slots, res, player, ply, lines):
    """Play random moves until the game ends. Returns the winner, 0 for a draw."""
    while ply < MAX_PLIES:
        moves = legal_moves(slots, res, player)
        if not moves:
            return 3 - player                  # no legal move loses
        play(slots, res, player, random.choice(moves))
        w = winner(slots, player, lines)
        if w:
            return w
        player, ply = 3 - player, ply + 1
    return 0


# SEARCH TREE

class Node:
    __slots__ = ("mover", "untried", "children", "visits", "reward")

    def __init__(self, mover):
        self.mover = mover         
        self.untried = None         # moves not added to the tree yet
        self.children = {}
        self.visits = 0
        self.reward = 0.0           # win = 1, draw = 0.5, loss = 0


def best_uct_child(node):
    log_visits = math.log(node.visits)
    return max(node.children.items(),
               key=lambda item: item[1].reward / item[1].visits
               + EXPLORATION * math.sqrt(log_visits / item[1].visits))


@register_agent("student_agent")
class MCTSAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "MCTS"
        self.calls = 0

    def step(self, board, reserves, player, opponent):
        deadline = time.perf_counter() + TIME_LIMIT
        ply = 2 * self.calls + player - 1
        self.calls += 1
        lines = line_cells()
        slots = [int(x) for x in board.reshape(48)]
        res = [None, [int(x) for x in reserves[1]], [int(x) for x in reserves[2]]]
        moves = legal_moves(slots, res, player)

        for move in moves:                     
            s, r = slots[:], [None, res[1][:], res[2][:]]
            play(s, r, player, move)
            if winner(s, player, lines) == player:
                return to_move(move)

        root = Node(3 - player)
        root.untried = moves[:]
        random.shuffle(root.untried)
        while time.perf_counter() < deadline:
            self.iterate(root, slots, res, player, ply, lines)
        best = max(root.children, key=lambda m: root.children[m].visits) if root.children else moves[0]
        return to_move(best)

    def iterate(self, root, slots, res, player, ply, lines):
        """One select / expand / random game / update pass, on copies of the position."""
        slots, res = slots[:], [None, res[1][:], res[2][:]]
        node, path = root, [root]
        while True:
            if node.untried is None:
                node.untried = legal_moves(slots, res, player)
                random.shuffle(node.untried)
                if not node.untried and not node.children:
                    result = 3 - player        
                    break
            if node.untried:                   
                move = node.untried.pop()
                play(slots, res, player, move)
                child = Node(player)
                node.children[move] = child
                path.append(child)
                result = winner(slots, player, lines)
                if not result and ply + 1 < MAX_PLIES:
                    result = random_game(slots, res, 3 - player, ply + 1, lines)
                break
            move, node = best_uct_child(node)  # select
            play(slots, res, player, move)
            path.append(node)
            result = winner(slots, player, lines)
            if result or ply + 1 >= MAX_PLIES:
                break
            player, ply = 3 - player, ply + 1
        for n in path:                         # update every node on the path
            n.visits += 1
            n.reward += 1.0 if result == n.mover else (0.5 if result == 0 else 0.0)


def to_move(move):
    size, dest, src = move
    return Move(None if src < 0 else (src // 4, src % 4), (dest // 4, dest % 4), size)
