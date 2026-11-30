"""Counts behind Table 1 and Section 3.3's decisive-game patterns. No model is fitted: every number is a
count or a mean of game results.

From this folder:
    python selfplay_stats.py data/corrected_cpu.jsonl data/corrected_gpu.jsonl    # Table 1 (AB-5's weights)
    python selfplay_stats.py data/first_cpu.jsonl data/first_gpu.jsonl            # AB-4's weights (uncorrected games)

For every position after a move (except a game's final move), the mover's result is 1 win, 0.5 draw,
0 loss. A feature's gap = mean result when the mover has more of it than the opponent - mean result
when the mover has less, in percentage points. Features other than threes only count positions where
both sides have the same number of threes and the opponent cannot win at once.
"""
import collections
import json
import sys
from multiprocessing import Pool

import mcts_selfplay as S

CENTRE, CORNERS = {5, 6, 9, 10}, {0, 3, 12, 15}
FEATURES = ("three", "two", "one", "corner", "centre", "buried", "large_in_reserve", "free_material", "coverable")


def square_type(c):
    return "centre" if c in CENTRE else "corner" if c in CORNERS else "edge"


def biggest_usable(slots, res, x):
    on_board = [S.top_size(slots, c) for c in range(16) if S.top_owner(slots, c) == x]
    in_reserve = [k for k in range(3) if res[x][k]]
    return max(on_board + in_reserve, default=-1)


def features(slots, res, x):
    """Equation (1)'s counts for player x, plus the two features left out of AB-5."""
    big, opp_big = biggest_usable(slots, res, x), biggest_usable(slots, res, 3 - x)
    f = collections.Counter()
    for line in S.LINES:
        n, live = 0, True
        for c in line:
            o, k = S.top_owner(slots, c), S.top_size(slots, c)
            if o == x:
                n += 1
            elif o == S.OBSTACLE or k >= big:
                live = False
        if live and n:
            f[("one", "two", "three")[n - 1]] += 1
    for c in range(16):
        if S.top_owner(slots, c) == x:
            k = S.top_size(slots, c)
            f["coverable"] += k < opp_big
            f["centre"] += c in CENTRE
            f["corner"] += c in CORNERS
            f["free_material"] += k + 1
        f["buried"] += sum(slots[c * 3 + k] == x for k in range(3)) - (S.top_owner(slots, c) == x)
    f["free_material"] += sum((k + 1) * res[x][k] for k in range(3))
    f["large_in_reserve"] = res[x][2]
    return f


def winning_moves(slots, res, x):
    """Moves of x that win at once."""
    out = []
    for m in S.legal_moves(slots, res, x):
        S.play(slots, res, x, m)
        if S.winner_after(slots, x, m) == x:
            out.append(m)
        S.undo(slots, res, x, m)
    return out


def lines_won(slots, x, m):
    """Lines x completes with winning move m (m already played)."""
    return [line for line in S.LINES if m[1] in line and all(S.top_owner(slots, c) == x for c in line)]


def game_stats(g):
    """Per-position counts and how the game was decided."""
    winner = g["winner"]
    moves = [tuple(m) for m in g["moves"]]
    slots, res = S.start(g["obstacle"], g["removed"])
    gaps = collections.Counter()           # (feature, sign of mover - opponent) -> [sum of results, positions]
    opp_can_win = [0.0, 0]
    threat = collections.defaultdict(lambda: [0.0, 0])
    p = 1
    for m in moves[:-1]:
        S.play(slots, res, p, m)
        opp = 3 - p
        r = 1.0 if winner == p else 0.5 if winner == 0 else 0.0
        opp_wins = bool(winning_moves(slots, res, opp))
        fp, fo = features(slots, res, p), features(slots, res, opp)
        d3 = fp["three"] - fo["three"]
        for name in FEATURES:
            if name != "three" and (opp_wins or d3):
                continue
            d = fp[name] - fo[name]
            if d:
                gaps[(name, d > 0, "sum")] += r
                gaps[(name, d > 0, "n")] += 1
        if opp_wins:
            opp_can_win[0] += r
            opp_can_win[1] += 1
        else:
            t = min(len({w[1] for w in winning_moves(slots, res, p)}), 2)
            threat[t][0] += r
            threat[t][1] += 1
        p = opp

    decided = None
    if g["reason"] == "revealed":
        decided = ("uncovering",)
    elif g["reason"] == "line":
        slots, res = S.start(g["obstacle"], g["removed"])
        p = 1
        for m in moves[:-2]:
            S.play(slots, res, p, m)
            p = 3 - p
        loser = p                                   # to move two plies before the end
        loser_has_large = res[loser][2] > 0
        stoppable = False
        for m in S.legal_moves(slots, res, loser):
            S.play(slots, res, loser, m)
            w = S.winner_after(slots, loser, m)
            if w == loser or (w == 0 and not winning_moves(slots, res, winner)):
                stoppable = True
            S.undo(slots, res, loser, m)
            if stoppable:
                break
        S.play(slots, res, loser, moves[-2])
        wins = winning_moves(slots, res, winner)
        squares = {w[1] for w in wins}
        if len(squares) >= 2:
            lines = {}
            for w in wins:
                S.play(slots, res, winner, w)
                lines.setdefault(w[1], []).extend(map(tuple, lines_won(slots, winner, w)))
                S.undo(slots, res, winner, w)
            crossing = set()
            ds = sorted(lines)
            for i, a in enumerate(ds):
                for b in ds[i + 1:]:
                    for la in lines[a]:
                        for lb in lines[b]:
                            crossing |= (set(la) & set(lb)) - {a, b}
            on_large = [c for c in crossing if S.top_owner(slots, c) == winner and S.top_size(slots, c) == 2]
            decided = ("fork", len(squares) == 2, bool(crossing), bool(on_large),
                       square_type(min(crossing)) if crossing else None)
        elif stoppable:
            decided = ("missed block",)
        else:
            decided = ("unstoppable", loser_has_large)
    return gaps, opp_can_win, dict(threat), decided, winner


def main(paths):
    games = [json.loads(line) for path in paths for line in open(path)]
    with Pool() as pool:
        rows = pool.map(game_stats, games, chunksize=8)
    gaps, opp_can_win, threat = collections.Counter(), [0.0, 0], collections.defaultdict(lambda: [0.0, 0])
    decided = collections.Counter()
    for g, o, t, d, _ in rows:
        gaps.update(g)
        opp_can_win = [opp_can_win[0] + o[0], opp_can_win[1] + o[1]]
        for k, (s, n) in t.items():
            threat[k][0] += s
            threat[k][1] += n
        if d:
            decided[d] += 1

    winners = collections.Counter(w for *_, w in rows)
    print(f"{len(games)} games: player 1 won {winners[1]}, player 2 won {winners[2]}, draws {winners[0]}")

    print("\nFeature gaps (mover's mean result when ahead - when behind, percentage points)")
    for name in FEATURES:
        a = (gaps[(name, True, "sum")], gaps[(name, True, "n")])
        b = (gaps[(name, False, "sum")], gaps[(name, False, "n")])
        pa, pb = 100 * a[0] / max(a[1], 1), 100 * b[0] / max(b[1], 1)
        print(f"  {name:17} {pa - pb:+6.2f}   ({pa:.2f}% of {a[1]} ahead, {pb:.2f}% of {b[1]} behind)")

    print("\nStrong-three proxy: mover's mean result by the number of squares it can win on next move")
    for k, label in ((0, "none"), (1, "one"), (2, "two or more")):
        s, n = threat[k]
        print(f"  {label:12} {100 * s / max(n, 1):.2f}%  ({s:.1f} points in {n} positions)")
    print(f"\nOpponent can win at once: mover's mean result {opp_can_win[0] / max(opp_can_win[1], 1):.3f} "
          f"in {opp_can_win[1]} positions")

    forks = {k: v for k, v in decided.items() if k[0] == "fork"}
    n_forks = sum(forks.values())
    two = {k: v for k, v in forks.items() if k[1]}           # forks with exactly two winning squares
    crossing = sum(v for k, v in two.items() if k[2])
    on_large = sum(v for k, v in two.items() if k[3])
    by_square = collections.Counter()
    for k, v in two.items():
        if k[2]:
            by_square[k[4]] += v
    unstoppable = {k: v for k, v in decided.items() if k[0] == "unstoppable"}
    print(f"\nDecisive games: {sum(decided.values())}")
    print(f"  fork (two or more winning squares): {n_forks}; of the {sum(two.values())} with exactly two, "
          f"the lines cross in {crossing} (crossing square {dict(by_square)}), on the winner's large piece in {on_large}")
    print(f"  single threat that could not be stopped: {sum(unstoppable.values())} "
          f"(loser had a large piece in reserve in {unstoppable.get(('unstoppable', True), 0)})")
    print(f"  single threat that could have been blocked: {decided[('missed block',)]}")
    print(f"  uncovering (the loser's move revealed a line): {decided[('uncovering',)]}")


if __name__ == "__main__":
    main(sys.argv[1:])
