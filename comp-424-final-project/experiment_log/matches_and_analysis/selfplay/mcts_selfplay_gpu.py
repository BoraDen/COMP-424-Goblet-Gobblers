"""GPU version of mcts_selfplay.py: many games at once, with the playouts run in batches on the GPU.

Same rules, same MCTS and same game records as mcts_selfplay.py, which it imports. The search trees
stay on the CPU. In each round, every game picks one leaf of its tree; then `playouts` playouts per
leaf all run together on the GPU (PyTorch, used only for array operations: nothing is learned), and
each leaf counts as that many visits.

Colab (Runtime > Change runtime type > T4 GPU), with mcts_selfplay.py in the same folder:
    !python mcts_selfplay_gpu.py --games 1000
Saving and reruns work as in mcts_selfplay.py; the default folder is gg_selfplay_gpu_v2
(v2: a node where the player to move can win at once always scores as that player's win).
"""
import argparse
import json
import os
import random
import time

import torch

import mcts_selfplay as cpu
from mcts_selfplay import MAX_PLIES, Node, legal_moves, play, undo, winner_after, start

DEFAULTS = dict(games=1000, iterations=800, playouts=16, exploration=1.0, explore_plies=6, seed=0)

# Every possible action: index = size * 272 + dest * 17 + (src + 1), src = -1 for a placement.
N_ACTIONS = 3 * 16 * 17
_a = torch.arange(N_ACTIONS)
A_SIZE, A_DEST, A_SRC = _a // 272, (_a // 17) % 16, _a % 17 - 1
A_SRC0 = A_SRC.clamp(min=0)
# Lines, plus a dummy line 10 so every cell has exactly 3 entries in THR (cells off the diagonals have 2).
LINE_CELLS = torch.tensor(cpu.LINES + [[0, 0, 0, 0]])
VALID = torch.tensor([True] * 10 + [False])
THR = torch.tensor([t + [10] * (3 - len(t)) for t in cpu.THROUGH])
IN_LINE = torch.zeros(11, 16, dtype=torch.bool)
for li, line in enumerate(cpu.LINES):
    IN_LINE[li, line] = True


def to(device):
    global A_SIZE, A_DEST, A_SRC, A_SRC0, LINE_CELLS, VALID, THR, IN_LINE
    A_SIZE, A_DEST, A_SRC, A_SRC0, LINE_CELLS, VALID, THR, IN_LINE = (
        t.to(device) for t in (A_SIZE, A_DEST, A_SRC, A_SRC0, LINE_CELLS, VALID, THR, IN_LINE))


def actions(s, r, p):
    """For n positions at once. s: slots (n, 16, 3), r: reserves (n, 3, 3), p: player to move (n,).
    Returns legal (n, A) and outcome (n, A): the winner right after each action, 0 if none."""
    n, opp = len(p), 3 - p
    s0, s1, s2 = s[..., 0], s[..., 1], s[..., 2]
    top_owner = torch.where(s2 > 0, s2, torch.where(s1 > 0, s1, s0))
    top_size = torch.where(s2 > 0, 2, torch.where(s1 > 0, 1, torch.where(s0 > 0, 0, -1)))
    open_size = torch.where(s0 == cpu.OBSTACLE, 9, top_size)        # obstacle: nothing fits
    below = torch.stack([torch.zeros_like(s0), s0, torch.where(s1 > 0, s1, s0)], dim=2)

    res_p = r[torch.arange(n), p]                                   # (n, 3)
    dest_ok = open_size[:, A_DEST] < A_SIZE
    place = (A_SRC < 0) & (res_p[:, A_SIZE] > 0)
    move = ((A_SRC >= 0) & (top_owner[:, A_SRC0] == p[:, None])
            & (top_size[:, A_SRC0] == A_SIZE) & (A_SRC != A_DEST))
    legal = dest_ok & (place | move)

    tl = top_owner[:, LINE_CELLS]                                   # (n, 11, 4)
    cnt_p = (tl == p[:, None, None]).sum(-1) * VALID
    cnt_o = (tl == opp[:, None, None]).sum(-1) * VALID
    below_src = below[:, A_SRC0, A_SIZE]                            # what a lifted piece uncovers

    # The mover wins: a line through dest whose 3 other cells are the mover's after the move.
    ld = THR[A_DEST]                                                # (A, 3)
    others = cnt_p[:, ld] - (top_owner[:, A_DEST] == p[:, None])[:, :, None].long()
    src_in = (A_SRC >= 0)[:, None] & IN_LINE[ld, A_SRC0[:, None]]
    lost_src = src_in & (below_src != p[:, None])[:, :, None]
    mover_win = ((others == 3) & ~lost_src & VALID[ld]).any(-1)
    # The opponent wins: lifting uncovers its piece and completes a line through src (not through dest).
    ls = THR[A_SRC0]
    opp_line = (cnt_o[:, ls] == 3) & ~IN_LINE[ls, A_DEST[:, None]] & VALID[ls]
    opp_win = (A_SRC >= 0) & (below_src == opp[:, None]) & opp_line.any(-1)

    outcome = torch.where(opp_win, opp[:, None], torch.where(mover_win, p[:, None], 0))
    return legal, outcome * legal


def playouts(s, r, p, ply):
    """Same playout rule as mcts_selfplay.playout, for n positions at once. Returns winners (n,)."""
    n, dev = len(p), p.device
    s, r, p, ply = s.clone(), r.clone(), p.clone(), ply.clone()
    result = torch.zeros(n, dtype=torch.long, device=dev)
    alive = ply < MAX_PLIES
    while alive.any():
        i = alive.nonzero().squeeze(1)
        si, ri, pi = s[i], r[i], p[i]
        legal, outcome = actions(si, ri, pi)
        has_legal = legal.any(1)
        wins = (outcome == pi[:, None]).any(1)
        safe = legal & (outcome == 0)
        has_safe = safe.any(1)
        pick = torch.where(has_safe[:, None], safe, legal)
        a = torch.where(pick, torch.rand(pick.shape, device=dev), -1.0).argmax(1)

        ended = ~has_legal | wins | ~has_safe
        result[i] = torch.where(~has_legal | (~wins & ~has_safe), 3 - pi, torch.where(wins, pi, 0))
        go = ~ended
        j, a, pj = i[go], a[go], pi[go]
        k, d, sc = A_SIZE[a], A_DEST[a], A_SRC[a]
        s[j, d, k] = pj
        moved = sc >= 0
        s[j[moved], sc[moved], k[moved]] = 0
        r[j[~moved], pj[~moved], k[~moved]] -= 1
        p[j] = 3 - pj
        ply[j] += 1
        alive[i] = go
        alive &= ply < MAX_PLIES                                    # 100 plies: draw (result stays 0)
    return result


# GAMES

class Game:
    def __init__(self, index, cfg):
        rng = random.Random(cfg["seed"] * 10_000_000 + index)          # same starts as the CPU version
        self.index, self.obstacle, self.removed = index, rng.randrange(16), rng.randrange(3)
        self.slots, self.res = start(self.obstacle, self.removed)
        self.p, self.ply, self.moves, self.values, self.t0 = 1, 0, [], [], time.time()
        self.winner, self.reason, self.root = None, None, None

    def record(self):
        return {"game": self.index, "obstacle": self.obstacle, "removed": self.removed,
                "moves": self.moves, "values": self.values, "winner": self.winner,
                "reason": self.reason, "plies": len(self.moves), "seconds": round(time.time() - self.t0, 1)}

    def apply(self, m, v):
        play(self.slots, self.res, self.p, m)
        self.moves.append(list(m))
        self.values.append(round(v, 3))
        w = winner_after(self.slots, self.p, m)
        if w:
            self.winner, self.reason = w, "line" if w == self.p else "revealed"
            return
        self.p, self.ply = 3 - self.p, self.ply + 1
        if self.ply >= MAX_PLIES:
            self.winner, self.reason = 0, "ply_cap"

    def start_move(self):
        """New search for the next move. Plays an immediate win (or ends the game) without searching."""
        while self.winner is None:
            moves = legal_moves(self.slots, self.res, self.p)
            if not moves:
                self.winner, self.reason = 3 - self.p, "no_moves"
                return
            win = next((m for m in moves if self.wins(m)), None)
            if win is None:
                self.root, self.iters = Node(3 - self.p), 0
                return
            self.apply(win, 1.0)

    def wins(self, m):
        play(self.slots, self.res, self.p, m)
        w = winner_after(self.slots, self.p, m)
        undo(self.slots, self.res, self.p, m)
        return w == self.p

    def finish_move(self, cfg):
        kids = list(self.root.children.items())
        if self.ply < cfg["explore_plies"]:
            m, n = random.choices(kids, weights=[n.visits for _, n in kids])[0]
        else:
            m, n = max(kids, key=lambda kv: kv[1].visits)
        self.apply(m, n.reward / n.visits)
        self.start_move()


def select(game, c):
    """One selection / expansion step (as in mcts_selfplay.iterate, without the playout).
    Returns (path, result) for a finished position, or (path, None, slots, res, p, ply) to play out."""
    slots, res = game.slots[:], [None, game.res[1][:], game.res[2][:]]
    p, ply, node = game.p, game.ply, game.root
    path = [node]
    while True:
        if node.untried is None:
            node.untried = cpu.moves_to_try(slots, res, p)
            if not node.untried and not node.children:
                return path, 3 - p
        if node.untried:
            m = node.untried.pop()
            play(slots, res, p, m)
            child = Node(p)
            node.children[m] = child
            path.append(child)
            w = winner_after(slots, p, m)
            if w or ply + 1 >= MAX_PLIES:
                return path, w
            return path, None, slots, res, 3 - p, ply + 1
        log_n = cpu.math.log(node.visits)
        m, node = max(node.children.items(), key=lambda kv: kv[1].reward / kv[1].visits
                      + c * cpu.math.sqrt(log_n / kv[1].visits))
        play(slots, res, p, m)
        path.append(node)
        w = winner_after(slots, p, m)
        if w or ply + 1 >= MAX_PLIES:
            return path, w
        p, ply = 3 - p, ply + 1


def backup(path, wins1, wins2, draws):
    total = wins1 + wins2 + draws
    for n in path:
        n.visits += total
        n.reward += (wins1 if n.mover == 1 else wins2) + 0.5 * draws


def run_round(games, cfg, device):
    k = cfg["playouts"]
    leaves = []
    for g in games:
        out = select(g, cfg["exploration"])
        if out[1] is None and len(out) == 6:
            leaves.append(out)
        else:
            w = out[1]
            backup(out[0], k * (w == 1), k * (w == 2), k * (w == 0))
    if leaves:
        s = torch.tensor([leaf[2] for leaf in leaves], device=device).view(-1, 16, 3)
        r = torch.tensor([[[0, 0, 0], leaf[3][1], leaf[3][2]] for leaf in leaves], device=device)
        p = torch.tensor([leaf[4] for leaf in leaves], device=device)
        ply = torch.tensor([leaf[5] for leaf in leaves], device=device)
        rep = lambda t: t.repeat_interleave(k, dim=0)
        res = playouts(rep(s), rep(r), rep(p), rep(ply)).view(-1, k)
        counts = torch.stack([(res == 1).sum(1), (res == 2).sum(1), (res == 0).sum(1)], 1).tolist()
        for leaf, (w1, w2, d) in zip(leaves, counts):
            backup(leaf[0], w1, w2, d)
    for g in games:
        g.iters += 1
        if g.iters >= cfg["iterations"]:
            g.finish_move(cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="/content/drive/MyDrive/gg_selfplay_gpu_v2")   # v2: immediate-win fix
    ap.add_argument("--games", type=int, help="total games wanted in this folder (default 1000)")
    ap.add_argument("--iterations", type=int, help="MCTS iterations per move (default 800)")
    ap.add_argument("--playouts", type=int, help="playouts per iteration, run on the GPU (default 16)")
    ap.add_argument("--exploration", type=float, help="UCT exploration constant (default 1.0)")
    ap.add_argument("--explore_plies", type=int, help="first plies chosen in proportion to visits (default 6)")
    ap.add_argument("--seed", type=int, help="base seed of the games (default 0)")
    ap.add_argument("--batch", type=int, default=512, help="games played at the same time (speed only)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    to(device)
    os.makedirs(args.out, exist_ok=True)
    cfg = cpu.load_config(args.out, args, DEFAULTS)
    games_path = os.path.join(args.out, "games.jsonl")
    done = cpu.load_games(games_path)
    have = {g["game"] for g in done}
    todo = [i for i in range(cfg["games"]) if i not in have]
    tally = {0: 0, 1: 0, 2: 0}
    for g in done:
        tally[g["winner"]] += 1
    print(f"device {device}, settings {cfg}\n{len(have)} games saved, {len(todo)} to play, "
          f"{args.batch} at a time", flush=True)

    todo.reverse()
    active = []
    with open(games_path, "a") as f:
        while todo or active:
            while todo and len(active) < args.batch:
                g = Game(todo.pop(), cfg)
                g.start_move()
                active.append(g)
            run_round([g for g in active if g.winner is None], cfg, device)
            for g in [g for g in active if g.winner is not None]:
                active.remove(g)
                f.write(json.dumps(g.record()) + "\n")
                f.flush()
                os.fsync(f.fileno())
                tally[g.winner] += 1
                print(f"{sum(tally.values())}/{cfg['games']}  P1 wins {tally[1]}  P2 wins {tally[2]}  "
                      f"draws {tally[0]}  (game {g.index}: {len(g.moves)} plies, "
                      f"{g.reason}, {round(time.time() - g.t0)} s)", flush=True)


if __name__ == "__main__":
    main()
