"""Search statistics of the final agent (agents/student_agent.py, AB-5-K10F4) on positions from its games
(the measurements of Sections 3.2 and 3.3, Figure 1 and Tables 3-4).

From the repo root (numpy needed):
    python experiment_log/matches_and_analysis/search_stats.py timed GAMES [N]
        every move of AB-5-K10F4 in the first N games (default 100), searched again at the real 1.85 s limit:
        completed depth, breadth, nodes, by game phase (about 2.5 hours for 100 games)
    python experiment_log/matches_and_analysis/search_stats.py pruning GAMES [N]
        N positions (default 100: every 10th move of AB-5-K10F4, game by game), searched to fixed depths 3
        and 5 with no time limit: minimax vs full-width alpha-beta vs the selective search
    python experiment_log/matches_and_analysis/search_stats.py setups GAMES [GAMES ...]
        W/D/L of AB-5-K10F4 by removed piece size, obstacle type and seat
GAMES is a folder of .jsonl game records (saved with simulator.py --json), or the name of a folder in recorded/.
"""
import collections
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root
import helpers as H
import agents.student_agent as SA
from agents.student_agent import expand, evaluate, make_move, undo_move, INF

RECORDED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recorded")


def records(games):
    """Game records in a folder of .jsonl files, in file order."""
    folder = games if os.path.isdir(games) else os.path.join(RECORDED, games)
    for f in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
        for line in open(f):
            yield json.loads(line)


def final_seat(rec):
    """Seat of AB-5-K10F4 (recorded as student_agent, or as players/ab_g3_fast: the same agent's experiment copy)."""
    return 1 if rec["players"]["1"]["agent"] in ("student_agent", "players/ab_g3_fast") else 2


class Counted(SA.StudentAgent):
    """The final agent with counters. search and search_root are copies of the agent's, plus counting;
    beam=False searches every move, prune=False turns off the alpha-beta cutoffs."""
    beam, prune = True, True

    def reset(self, ply):
        self.root_ply = ply
        self.nodes = self.evals = self.extra = 0
        self.legal, self.kept, self.searched = [], [], []   # per inner node (depth >= 2)
        self.done, self.root_moves, self.root_finished = 0, 0, 0

    def search(self, depth, alpha, beta, ply, player):
        if time.perf_counter() > self.deadline:
            raise SA.Timeout
        moves, scores, final, forcing = expand(self.board, self.reserves, player, ply, evaluate)
        self.nodes += 1
        self.evals += len(moves)
        if not moves:
            return -(SA.WIN - ply)
        order = np.argsort(-scores, kind="stable").tolist()
        scores, final, forcing = scores.tolist(), final.tolist(), forcing.tolist()
        if depth == 1:
            return scores[order[0]]
        if self.beam:
            extra = [i for i in order[SA.BEAM:] if forcing[i]][:SA.FORCING_EXTRA]
            order = order[:SA.BEAM] + extra
            self.extra += len(extra)
        self.legal.append(len(moves))
        self.kept.append(len(order))
        best, n = -INF, 0
        for i in order:
            n += 1
            if final[i]:
                val = scores[i]
            else:
                make_move(self.flat, self.reserves, player, moves[i])
                val = -self.search(depth - 1, -beta, -alpha, ply + 1, 3 - player)
                undo_move(self.flat, self.reserves, player, moves[i])
            best = max(best, val)
            alpha = max(alpha, best)
            if self.prune and alpha >= beta:
                break
        self.searched.append(n)
        return best

    def search_root(self, children, depth, ply, player):
        alpha, best_mv, scored = -INF, None, []
        self.partial = None
        self.root_moves, self.root_finished = len(children), 0
        for score, mv, final in children:
            if final:
                val = score
            else:
                make_move(self.flat, self.reserves, player, mv)
                val = -self.search(depth - 1, -INF, -alpha if self.prune else INF, ply + 1, 3 - player)
                undo_move(self.flat, self.reserves, player, mv)
            scored.append((val, mv, final))
            self.root_finished += 1
            if val > alpha:
                alpha, best_mv = val, mv
            self.partial = (best_mv, alpha)
        scored.sort(key=lambda c: (c[1] is not best_mv, -c[0]))
        self.done = depth
        return best_mv, alpha, scored


def positions(games, n_games, every=1):
    """(game record, board, reserves, ply, seat) for AB-5-K10F4's moves in the first n_games games."""
    for n, rec in enumerate(records(games)):
        if n == n_games:
            break
        me = final_seat(rec)
        board, reserves, _, _ = H.new_game(rec["seed"])
        for m in rec["moves"]:
            if m["player"] == me and (m["ply"] - me + 1) % every == 0:
                yield rec, board.copy(), reserves.copy(), m["ply"], me
            src = None if m["src"] is None else tuple(m["src"])
            H.execute_move(board, reserves, m["player"], H.Move(src, tuple(m["dest"]), m["size"]))


def obstacle_type(rc):
    return ("centre", "edge", "corner")[sum(x in (0, 3) for x in rc)]


def phase(ply):
    return "opening (0-19)" if ply < 20 else "middle (20-59)" if ply < 60 else "late (60-99)"


def timed(games, n_games=100):
    rows = []
    for rec, board, reserves, ply, me in positions(games, n_games):
        a = Counted()
        a.calls = (ply - me + 1) // 2
        a.reset(ply)
        a.step(board, reserves, me, 3 - me)
        rows.append(dict(ply=ply, seat=me, obstacle=obstacle_type(rec["obstacle"]), removed="SML"[rec["removed_size"]],
                         depth=a.done, root_moves=a.root_moves, root_finished=a.root_finished, nodes=a.nodes,
                         extra=a.extra, legal=sum(a.legal), kept=sum(a.kept), searched=sum(a.searched),
                         inner=len(a.legal)))
    d = np.array([r["depth"] for r in rows])
    print(f"{len(rows)} moves. Completed depth: mean {d.mean():.2f}, median {np.median(d):.0f}, max {d.max()}")
    print("Depth distribution:", {int(k): int(v) for k, v in zip(*np.unique(d, return_counts=True))})
    part = [r["root_finished"] / r["root_moves"] for r in rows if r["root_moves"] and r["root_finished"] < r["root_moves"]]
    print(f"Last iteration out of time in {100 * len(part) / len(rows):.0f}% of moves, with "
          f"{100 * np.mean(part):.0f}% of root moves already searched one ply deeper on average")
    for key, group in (("all", lambda r: "all"), ("phase", lambda r: phase(r["ply"]))):
        print(f"\nby {key}: moves | depth mean | root legal moves | nodes/move | inner nodes: legal -> kept -> searched | forcing added")
        by = collections.defaultdict(list)
        for r in rows:
            by[group(r)].append(r)
        for g in sorted(by):
            rs = by[g]
            inner = max(sum(r["inner"] for r in rs), 1)
            print(f"  {g:15} {len(rs):4} | {np.mean([r['depth'] for r in rs]):.2f} | "
                  f"{np.mean([r['root_moves'] for r in rs]):5.1f} | {np.mean([r['nodes'] for r in rs]):6.0f} | "
                  f"{sum(r['legal'] for r in rs) / inner:5.1f} -> {sum(r['kept'] for r in rs) / inner:5.1f} -> "
                  f"{sum(r['searched'] for r in rs) / inner:4.1f} | {sum(r['extra'] for r in rs) / inner:.2f}")
    return rows


def pruning(games, n_positions=100):
    """Depth 3: minimax, full-width alpha-beta and the final agent's selective search. Depth 5: the two
    alpha-beta versions (minimax without pruning is too slow). Uses every 10th move until n_positions."""
    configs = (("minimax, full width", False, False, 3), ("alpha-beta, full width", False, True, 3),
               ("alpha-beta, k = 10, f = 4", True, True, 3),
               ("alpha-beta, full width", False, True, 5), ("alpha-beta, k = 10, f = 4", True, True, 5))
    rows = []
    games_used = set()
    for rec, board, reserves, ply, me in positions(games, -1, every=10):
        if len(rows) == n_positions:
            break
        if ply + 5 > SA.MAX_PLIES:
            continue
        games_used.add((rec["seed"], rec["players"]["1"]["agent"]))
        row = {}
        for name, beam, prune, depth in configs:
            a = Counted()
            a.beam, a.prune = beam, prune
            a.board, a.reserves = board.copy(), reserves.copy()
            a.flat = a.board.reshape(16, 3)
            a.deadline = float("inf")
            moves, scores, final, _ = expand(a.board, a.reserves, me, ply, evaluate)
            children = sorted(zip(scores.tolist(), moves, final.tolist()), key=lambda c: -c[0])
            a.reset(ply)
            best, value, _ = a.search_root(children, depth, ply, me)
            row[f"{name}, depth = {depth}"] = dict(nodes=a.nodes, evals=a.evals, value=value, move=list(best))
        rows.append(row)
    print(f"{len(rows)} positions from {len(games_used)} games. Mean nodes expanded | mean positions evaluated | same move as full width")
    for k in rows[0]:
        ref = "alpha-beta, full width" + k[k.index(", depth"):]
        same = np.mean([r[k]["move"] == r[ref]["move"] for r in rows])
        print(f"  {k:36} {np.mean([r[k]['nodes'] for r in rows]):7.0f} | {np.mean([r[k]['evals'] for r in rows]):8.0f} | {100 * same:.0f}%")
    # full-width alpha-beta must return the exact minimax value
    assert all(r["alpha-beta, full width, depth = 3"]["value"] == r["minimax, full width, depth = 3"]["value"] for r in rows)
    print("Full-width alpha-beta returned the minimax value on every position.")
    return rows


def setups(*folders):
    rows = []
    for games in folders:
        for rec in records(games):
            me = final_seat(rec)
            rows.append(dict(removed="SML"[rec["removed_size"]] + " removed", obstacle=obstacle_type(rec["obstacle"]),
                             seat=f"P{me}", plies=rec["plies"],
                             result="W" if rec["winner"] == me else "D" if rec["winner"] == 0 else "L"))
    print(f"{len(rows)} games")
    for key in ("removed", "obstacle", "seat"):
        print(f"\nby {key}: games | W / D / L | score | mean length (plies)")
        by = collections.defaultdict(list)
        for r in rows:
            by[r[key]].append(r)
        for g in sorted(by):
            c = collections.Counter(r["result"] for r in by[g])
            n = len(by[g])
            print(f"  {g:10} {n:4} | {c['W']:3} / {c['D']:3} / {c['L']:3} | {100 * (c['W'] + c['D'] / 2) / n:5.1f}% | "
                  f"{np.mean([r['plies'] for r in by[g]]):.1f}")
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    mode, rest = args[0], args[1:]
    if mode == "setups":
        setups(*rest)
    else:
        {"timed": timed, "pruning": pruning}[mode](rest[0], *map(int, rest[1:]))
