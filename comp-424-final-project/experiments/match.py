"""Play a match of seat-swapped pairs between two agents and print the totals.

Each pair uses one starting configuration (seed) and plays it twice with the seats swapped.
The pairs are split over WORKERS simulator processes (default 10) that run at the same time.
"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

RESULT = re.compile(r"(\S+)\s*: W\s+(\d+)\s+D\s+(\d+)\s+L\s+(\d+).*as P1: (\d+)/\d+\s+as P2: (\d+)/")
TIMES = re.compile(r"step time\s+(\S+)\s*: max ([\d.]+) s\s+mean ([\d.]+) s\s+soft-timeouts (\d+)\s+"
                   r"illegal (\d+)\s+exceptions (\d+)\s+forfeits (\d+)")


def play(agent_1, agent_2, pairs, seed):
    cmd = [sys.executable, "simulator.py", "--player_1", agent_1, "--player_2", agent_2,
           "--autoplay", "--autoplay_runs", str(2 * pairs), "--seed", str(seed)]
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def main():
    agent_1, agent_2 = sys.argv[1], sys.argv[2]
    pairs, first_seed = int(sys.argv[3]), int(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    sizes = [pairs // workers + (i < pairs % workers) for i in range(workers)]
    seeds = [first_seed + sum(sizes[:i]) for i in range(workers)]
    jobs = [(agent_1, agent_2, n, s) for n, s in zip(sizes, seeds) if n]
    with ThreadPoolExecutor(len(jobs)) as pool:
        outputs = list(pool.map(lambda job: play(*job), jobs))

    totals = {a: dict(W=0, D=0, L=0, p1=0, p2=0, slowest=0.0, mean_sum=0.0, runs=0, strikes=0)
              for a in (agent_1, agent_2)}
    for out in outputs:
        for line in out.splitlines():
            m = RESULT.match(line)
            if m:
                t = totals[m.group(1)]
                for key, g in zip(("W", "D", "L", "p1", "p2"), range(2, 7)):
                    t[key] += int(m.group(g))
            m = TIMES.match(line)
            if m:
                t = totals[m.group(1)]
                t["slowest"] = max(t["slowest"], float(m.group(2)))
                t["mean_sum"] += float(m.group(3))
                t["runs"] += 1
                t["strikes"] += sum(int(m.group(g)) for g in range(4, 8))

    for agent, t in totals.items():
        games = max(t["W"] + t["D"] + t["L"], 1)
        score = 100 * (t["W"] + 0.5 * t["D"]) / games
        print(f"{agent}: W {t['W']}  D {t['D']}  L {t['L']}  score {score:.1f}%  "
              f"wins as P1 {t['p1']}, as P2 {t['p2']}  "
              f"move time mean {t['mean_sum'] / max(t['runs'], 1):.2f} s, max {t['slowest']:.2f} s  "
              f"strikes {t['strikes']}")


if __name__ == "__main__":
    main()
