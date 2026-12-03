"""Plays the report's matches (seat-swapped pairs) and prints their totals.

From the repo root:
    python experiment_log/matches_and_analysis/run_matches.py summary            # totals of the recorded games
    python experiment_log/matches_and_analysis/run_matches.py run table6 [--workers 8]
    python experiment_log/matches_and_analysis/run_matches.py summary --new      # totals of your own runs
Pick groups (table2, dataset400, table6) or single match folders; none = all. In Docker (Linux, as recorded):
    bash docker/gg.sh python experiment_log/matches_and_analysis/run_matches.py run table6

Each pair is one simulator process: one starting configuration (seed) played twice with the seats
swapped. Its output goes to results/<match>/<seed>.txt and its moves to <seed>.jsonl. Pairs already
saved are skipped, so a stopped run continues where it left off. The games the report's numbers come
from are in recorded/ (same layout).
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = "experiment_log/agents/"
FINAL = "student_agent"                    # AB-5-K10F4 = agents/student_agent.py

# group, match folder, agent 1, agent 2, first seed, pairs, seconds per move, tournament limits (--strict)
MATCHES = [
    ("table2", "ab_5_k10f4_vs_random_agent", FINAL, "random_agent", 80000, 50, 1.85, True),
    ("table2", "ab_5_k10f4_vs_greedy_agent", FINAL, "greedy_agent", 80100, 50, 1.85, True),
    ("table2", "ab_5_k10f4_vs_alphabeta_agent", FINAL, "agents/alphabeta_agent.py", 90000, 50, 1.85, True),
    ("table2", "ab_5_k10f4_vs_mcts_agent", FINAL, "agents/mcts_agent.py", 90000, 50, 1.85, True),
    ("dataset400", "dataset400_vs_ab_3", FINAL, A + "ab_3.py", 82000, 100, 1.85, False),
    ("dataset400", "dataset400_vs_ab_3_k10f4", FINAL, A + "ab_3_k10f4.py", 82000, 50, 1.85, False),
    ("dataset400", "dataset400_vs_ab_4_k10f4", FINAL, A + "ab_4_k10f4.py", 82000, 50, 1.85, False),
    ("table6", "mcts_random_vs_greedy_agent", A + "mcts_random.py", "greedy_agent", 14000, 10, 1.5, False),
    ("table6", "mcts_rule_based_vs_greedy_agent", A + "mcts_rule_based.py", "greedy_agent", 14000, 10, 1.5, False),
    ("table6", "ab_5_k10f4_vs_ab_1", FINAL, A + "ab_1.py", 81100, 50, 1.85, False),
    ("table6", "ab_5_k10f4_vs_ab_2", FINAL, A + "ab_2.py", 81100, 50, 1.85, False),
    ("table6", "ab_5_k10f4_vs_ab_3_k10f4", FINAL, A + "ab_3_k10f4.py", 81100, 50, 1.85, False),
    ("table6", "ab_5_k10f4_vs_ab_4_k10f4", FINAL, A + "ab_4_k10f4.py", 81100, 50, 1.85, False),
    ("table6", "ab_5_k10f4_vs_ab_5", FINAL, A + "ab_5.py", 81100, 50, 1.85, False),
    ("table6", "ab_5_k10f4_vs_ab_5_k10f0", FINAL, A + "ab_5_k10f0.py", 81100, 50, 1.85, False),
    ("table6", "ab_5_k10f4_vs_ab_5_k15f4", FINAL, A + "ab_5_k15f4.py", 81100, 50, 1.85, False),
]

RESULT = re.compile(r"(\S+)\s*: W\s+(\d+)\s+D\s+(\d+)\s+L\s+(\d+).*as P1: (\d+)/\d+\s+as P2: (\d+)/")
TIMES = re.compile(r"step time\s+(\S+)\s*: max ([\d.]+) s\s+mean ([\d.]+) s\s+soft-timeouts (\d+)\s+"
                   r"illegal (\d+)\s+exceptions (\d+)\s+forfeits (\d+)")
SEEDS = re.compile(r"seeds (\d+)\.\.(\d+)")


def run_pair(a1, a2, seed, seconds, strict, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    moves = path.with_suffix(".jsonl")
    moves.unlink(missing_ok=True)              # --json appends, so a retried pair starts clean
    cmd = [sys.executable, "simulator.py", "--player_1", a1, "--player_2", a2, "--autoplay",
           "--autoplay_runs", "2", "--seed", str(seed), "--json", str(moves)] + (["--strict"] if strict else [])
    out = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, GG_TIME=str(seconds))).stdout
    if sum(bool(RESULT.match(line)) for line in out.splitlines()) != 2:
        raise RuntimeError(f"{a1} vs {a2} seed {seed}: no result in the simulator output")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(out)
    tmp.replace(path)                          # only finished pairs appear under their real name


def pair_files(folder, first, pairs):
    """Saved outputs whose seeds fall in [first, first + pairs)."""
    out = []
    for f in sorted(folder.glob("*.txt")):
        text = f.read_text()
        m = SEEDS.search(text)
        lo = int(m.group(1)) if m else int(f.stem)
        if first <= lo < first + pairs:
            out.append(text)
    return out


def totals(outputs):
    """Per agent: W, D, L, wins as P1 / P2, mean and max move time, strikes (soft timeouts, illegal
    moves, exceptions, forfeits)."""
    t = {}
    for out in outputs:
        for line in out.splitlines():
            m = RESULT.match(line)
            if m:
                a = t.setdefault(m.group(1), dict(W=0, D=0, L=0, p1=0, p2=0, max=0.0, mean=0.0, runs=0, strikes=0))
                for key, g in zip(("W", "D", "L", "p1", "p2"), range(2, 7)):
                    a[key] += int(m.group(g))
            m = TIMES.match(line)
            if m:
                a = t.setdefault(m.group(1), dict(W=0, D=0, L=0, p1=0, p2=0, max=0.0, mean=0.0, runs=0, strikes=0))
                a["max"] = max(a["max"], float(m.group(2)))
                a["mean"] += float(m.group(3))
                a["runs"] += 1
                a["strikes"] += sum(int(m.group(g)) for g in range(4, 8))
    return t


def summary(folder, picked):
    seen = set()
    for group, name, a1, a2, first, pairs, seconds, strict in MATCHES:
        if not picked & {group, name} or (name, first) in seen:
            continue
        seen.add((name, first))
        outs = pair_files(folder / name, first, pairs)
        print(f"{name}, seeds {first}-{first + pairs - 1} ({seconds} s per move{', strict' if strict else ''}): "
              f"{len(outs)} files")
        for agent, a in totals(outs).items():
            games = max(a["W"] + a["D"] + a["L"], 1)
            print(f"    {agent:40} W/D/L {a['W']}/{a['D']}/{a['L']}  score {100 * (a['W'] + a['D'] / 2) / games:.1f}%  "
                  f"wins as P1/P2 {a['p1']}/{a['p2']}  move time mean {a['mean'] / max(a['runs'], 1):.2f} s, "
                  f"max {a['max']:.2f} s  strikes {a['strikes']}")


def main():
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 8
    known = {m[0] for m in MATCHES} | {m[1] for m in MATCHES}
    picked = {a for a in args[1:] if a in known} or known        # groups or match folders; none = all
    if args and args[0] == "summary":
        summary(HERE / ("results" if "--new" in args else "recorded"), picked)
        return
    jobs = {(name, s): (a1, a2, s, seconds, strict, HERE / "results" / name / f"{s}.txt")
            for group, name, a1, a2, first, pairs, seconds, strict in MATCHES if picked & {group, name}
            for s in range(first, first + pairs)}
    todo = [j for j in jobs.values() if not j[-1].exists()]
    print(f"{len(todo)} pairs to play", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(run_pair, *job): job for job in todo}
        for f in as_completed(futures):
            a1, a2, s = futures[f][:3]
            try:
                f.result()
                print(f"done: {a1} vs {a2} seed {s}", flush=True)
            except Exception as e:             # keep going; the pair is retried on the next start
                print(f"FAILED: {e}", flush=True)


if __name__ == "__main__":
    main()
