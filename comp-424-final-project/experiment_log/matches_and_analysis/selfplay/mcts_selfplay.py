"""MCTS self-play for Goblet Gobblers (4x4, 4 in a line, one obstacle, board moves allowed).

No learned model: every position is judged only by playouts the search runs itself (allowed by the
course rules). The saved games are used later to count which patterns come before a win.

Self-contained (stdlib only), so it runs on Google Colab without the project files. In Colab:

    from google.colab import drive
    drive.mount('/content/drive')
    !python mcts_selfplay.py --games 2000          # first run
    !python mcts_selfplay.py --games 4000          # rerun: continues, and can raise the number of games

Locally (from this folder; games go to ./gg_selfplay_v2 when Google Drive is not mounted):

    python mcts_selfplay.py --games 1000 --workers 8

Saving and reruns:
- Every finished game is appended at once to OUT/games.jsonl (one JSON line per game), so a
  disconnect loses at most the games that were being played.
- The settings are saved to OUT/config.json on the first run and loaded on every rerun, so all games
  of one folder are played with the same settings. Only --games can change on a rerun.
  For other settings, use a new --out folder.
- Each game has a fixed index and seed, so a rerun plays exactly the games that are missing.

Game record: {"game", "obstacle" (cell r*4+c), "removed" (size 0 small, 1 medium, 2 large),
"moves" ([size, dest, src], src -1 for a placement), "values" (search win rate of each played move,
for the player who played it), "winner" (0 draw, 1, 2), "reason" (line, revealed, no_moves, ply_cap), "plies"}.
"""
import argparse
import json
import math
import os
import random
import time
from multiprocessing import Pool

MAX_PLIES = 100
OBSTACLE = 3

LINES = ([[r * 4 + c for c in range(4)] for r in range(4)]
         + [[r * 4 + c for r in range(4)] for c in range(4)]
         + [[i * 5 for i in range(4)], [3 + i * 3 for i in range(4)]])
THROUGH = [[li for li, line in enumerate(LINES) if cell in line] for cell in range(16)]


# RULES
# slots[cell * 3 + size] = owner of that size's slot in the cell (0 empty, 1, 2, 3 obstacle).
# res[player][size] = pieces of that size still in the player's reserve (res[0] unused).

def top_owner(slots, c):
    b = c * 3
    return slots[b + 2] or slots[b + 1] or slots[b]


def top_size(slots, c):
    b = c * 3
    return 2 if slots[b + 2] else 1 if slots[b + 1] else 0 if slots[b] else -1


def legal_moves(slots, res, p):
    """(size, dest, src) tuples, src = -1 for a placement from the reserve."""
    open_size = [-2 if slots[c * 3] == OBSTACLE else top_size(slots, c) for c in range(16)]
    moves = []
    for k in range(3):
        if res[p][k]:
            moves += [(k, d, -1) for d in range(16) if -2 < open_size[d] < k]
    for s in range(16):
        k = open_size[s]
        if k >= 0 and top_owner(slots, s) == p:
            moves += [(k, d, s) for d in range(16) if d != s and -2 < open_size[d] < k]
    return moves


def play(slots, res, p, move):
    size, dest, src = move
    if src < 0:
        res[p][size] -= 1
    else:
        slots[src * 3 + size] = 0
    slots[dest * 3 + size] = p


def undo(slots, res, p, move):
    size, dest, src = move
    slots[dest * 3 + size] = 0
    if src < 0:
        res[p][size] += 1
    else:
        slots[src * 3 + size] = p


def winner_after(slots, mover, move):
    """Winner right after `mover` played `move`, 0 if none. Only lines through the changed cells can
    be new. The opponent's line counts first (uncovering rule)."""
    lines = THROUGH[move[1]] + (THROUGH[move[2]] if move[2] >= 0 else [])
    mine = False
    for li in lines:
        line = LINES[li]
        o = top_owner(slots, line[0])
        if o in (1, 2) and all(top_owner(slots, c) == o for c in line[1:]):
            if o != mover:
                return o
            mine = True
    return mover if mine else 0


def start(obstacle, removed):
    slots = [0] * 48
    slots[obstacle * 3:obstacle * 3 + 3] = [OBSTACLE] * 3
    reserve = [3, 3, 3]
    reserve[removed] -= 1
    return slots, [None, reserve[:], reserve[:]]


# MCTS

def playout(slots, res, p, ply):
    """Play to the end: win at once if possible, never uncover the opponent's line if avoidable,
    otherwise a random move. Returns the winner, 0 for a draw."""
    while ply < MAX_PLIES:
        moves = legal_moves(slots, res, p)
        if not moves:
            return 3 - p                       # no legal move loses
        safe = []
        for m in moves:
            play(slots, res, p, m)
            w = winner_after(slots, p, m)
            undo(slots, res, p, m)
            if w == p:
                return p
            if w == 0:
                safe.append(m)
        m = random.choice(safe or moves)
        play(slots, res, p, m)
        if not safe:
            return 3 - p                       # every move uncovers a line of the opponent
        p, ply = 3 - p, ply + 1
    return 0


class Node:
    __slots__ = ("mover", "untried", "children", "visits", "reward")

    def __init__(self, mover):
        self.mover = mover                     # the player who made the move into this node
        self.untried = None
        self.children = {}
        self.visits = 0
        self.reward = 0.0                      # for `mover`: win 1, draw 0.5, loss 0


def winning_move(slots, res, p, moves):
    """A move of p that wins at once, or None."""
    for m in moves:
        play(slots, res, p, m)
        w = winner_after(slots, p, m)
        undo(slots, res, p, m)
        if w == p:
            return m
    return None


def moves_to_try(slots, res, p):
    """The moves a tree node will expand, in random order. If p can win at once, only that move:
    the node then always scores as a win for p, so the move that led to it is seen as lost.
    (Without this, the opponent's other replies pull a losing move's score back towards 50%.)"""
    moves = legal_moves(slots, res, p)
    win = winning_move(slots, res, p, moves)
    if win:
        return [win]
    random.shuffle(moves)
    return moves


def iterate(root, slots, res, p, ply, c):
    slots, res = slots[:], [None, res[1][:], res[2][:]]
    node, path = root, [root]
    while True:
        if node.untried is None:
            node.untried = moves_to_try(slots, res, p)
            if not node.untried and not node.children:
                result = 3 - p                 # no legal move loses
                break
        if node.untried:                       # expand one new move, then play out
            m = node.untried.pop()
            play(slots, res, p, m)
            child = Node(p)
            node.children[m] = child
            path.append(child)
            result = winner_after(slots, p, m)
            if not result and ply + 1 < MAX_PLIES:
                result = playout(slots, res, 3 - p, ply + 1)
            break
        log_n = math.log(node.visits)
        m, node = max(node.children.items(), key=lambda kv: kv[1].reward / kv[1].visits
                      + c * math.sqrt(log_n / kv[1].visits))
        play(slots, res, p, m)
        path.append(node)
        result = winner_after(slots, p, m)
        if result or ply + 1 >= MAX_PLIES:
            break
        p, ply = 3 - p, ply + 1
    for n in path:
        n.visits += 1
        n.reward += 1.0 if result == n.mover else 0.5 if result == 0 else 0.0


def choose(slots, res, p, ply, cfg):
    """Returns (move, win rate of the move for p)."""
    win = winning_move(slots, res, p, legal_moves(slots, res, p))
    if win:                                    # an immediate win needs no search
        return win, 1.0
    root = Node(3 - p)
    for _ in range(cfg["iterations"]):
        iterate(root, slots, res, p, ply, cfg["exploration"])
    kids = list(root.children.items())
    if ply < cfg["explore_plies"]:             # vary the openings: pick in proportion to visits
        m, n = random.choices(kids, weights=[n.visits for _, n in kids])[0]
    else:
        m, n = max(kids, key=lambda kv: kv[1].visits)
    return m, n.reward / n.visits


def play_game(job):
    index, cfg = job
    random.seed(cfg["seed"] * 10_000_000 + index)
    obstacle, removed = random.randrange(16), random.randrange(3)
    slots, res = start(obstacle, removed)
    moves, values, p, ply, t0 = [], [], 1, 0, time.time()
    winner, reason = 0, "ply_cap"
    while ply < MAX_PLIES:
        if not legal_moves(slots, res, p):
            winner, reason = 3 - p, "no_moves"
            break
        m, v = choose(slots, res, p, ply, cfg)
        play(slots, res, p, m)
        moves.append(list(m))
        values.append(round(v, 3))
        w = winner_after(slots, p, m)
        if w:
            winner, reason = w, "line" if w == p else "revealed"
            break
        p, ply = 3 - p, ply + 1
    return {"game": index, "obstacle": obstacle, "removed": removed, "moves": moves, "values": values,
            "winner": winner, "reason": reason, "plies": len(moves), "seconds": round(time.time() - t0, 1)}


# SAVING AND RERUNS

def load_games(path):
    """Finished games in the file. A cut-off last line (from a disconnect) is removed."""
    if not os.path.exists(path):
        return []
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)
            data = data[:data.rfind(b"\n") + 1]
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


DEFAULTS = dict(games=1000, iterations=1500, exploration=1.0, explore_plies=6, seed=0)


def load_config(out, args, defaults=DEFAULTS):
    """Settings saved in OUT/config.json on the first run, loaded on reruns. Only settings that
    change the games are saved (not --out or --workers)."""
    path = os.path.join(out, "config.json")
    asked = {k: v for k, v in vars(args).items() if k in defaults and v is not None}
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        for k, v in asked.items():
            if k != "games" and v != cfg[k]:
                print(f"note: keeping saved {k} = {cfg[k]} (asked {v}); use a new --out folder to change it")
        cfg["games"] = asked.get("games", cfg["games"])
        print(f"loaded settings from {path}")
    else:
        cfg = dict(defaults)
        cfg.update(asked)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    drive = "/content/drive/MyDrive"
    ap.add_argument("--out", default=os.path.join(drive if os.path.isdir(drive) else ".", "gg_selfplay_v2"))   # v2: immediate-win fix
    ap.add_argument("--games", type=int, help="total games wanted in this folder (default 1000)")
    ap.add_argument("--iterations", type=int, help="MCTS iterations per move (default 1500)")
    ap.add_argument("--exploration", type=float, help="UCT exploration constant (default 1.0)")
    ap.add_argument("--explore_plies", type=int, help="first plies chosen in proportion to visits (default 6)")
    ap.add_argument("--seed", type=int, help="base seed of the games (default 0)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.out, args)
    games_path = os.path.join(args.out, "games.jsonl")
    done = load_games(games_path)
    have = {g["game"] for g in done}
    todo = [(i, cfg) for i in range(cfg["games"]) if i not in have]
    tally = {0: 0, 1: 0, 2: 0}
    for g in done:
        tally[g["winner"]] += 1
    print(f"settings {cfg}\n{len(have)} games saved, {len(todo)} to play, {args.workers} workers", flush=True)

    with Pool(args.workers) as pool, open(games_path, "a") as f:
        for g in pool.imap_unordered(play_game, todo):
            f.write(json.dumps(g) + "\n")
            f.flush()
            os.fsync(f.fileno())
            tally[g["winner"]] += 1
            n = sum(tally.values())
            print(f"{n}/{cfg['games']}  P1 wins {tally[1]}  P2 wins {tally[2]}  draws {tally[0]}  "
                  f"(game {g['game']}: {g['plies']} plies, {g['reason']}, {g['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
