# Running our games and analysis

This guide shows how to play games between our agents and how to run the analysis from our report on your own games. The results won't match ours exactly, because the starting setups are random and the agents depend on timing, but they should look similar. Our own numbers are in [RESULTS.md](RESULTS.md).

## Setup

Run every command from the repo root, the folder that contains `simulator.py`. You need Python 3.11 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

We played our games on Linux in Docker. If you want to do the same, build the image once with `docker build -t gg-linux docker`, then put `bash docker/gg.sh` in front of any command below.

## The agents

- `student_agent` is our final agent, AB-5-K10F4.
- The other agents are in `experiment_log/agents/`: `ab_1.py` to `ab_5.py`, the beam variants (`ab_3_k10f4.py`, `ab_4_k10f4.py`, `ab_5_k10f0.py`, `ab_5_k15f4.py`), and the two MCTS agents (`mcts_random.py`, `mcts_rule_based.py`).
- The course baselines are `random_agent`, `greedy_agent`, `agents/alphabeta_agent.py` and `agents/mcts_agent.py`.

## Playing games

Use the course simulator. This plays 20 games between our final agent and AB-1, swapping seats after every game:

```
python simulator.py --player_1 student_agent --player_2 experiment_log/agents/ab_1.py --autoplay --autoplay_runs 20
```

Change `--player_2` to any other agent, and `--autoplay_runs` to the number of games you want. Each game takes about three minutes, because both agents use most of their 1.85 s on every move.

Some useful options:

- `--strict` plays under the tournament's limits. We used it for the games against the four course baselines.
- `--json games/ab_1/games.jsonl` saves every game's moves to a file, which the analysis below needs. Create the folder first.
- To play several matches at once, run several commands in separate terminals. Don't run more games at once than your computer has cores, or the agents slow down and can get strikes.

Our experiment agents read their time per move from `GG_TIME` (1.85 s by default). We played the MCTS matches at 1.5 s per move:

```
GG_TIME=1.5 python simulator.py --player_1 experiment_log/agents/mcts_rule_based.py --player_2 greedy_agent --autoplay --autoplay_runs 20
```

## Analysing the search

`search_stats.py` takes games saved with `--json` and searches the final agent's positions again to measure how it searches. Point it at the folder of saved games:

```
python experiment_log/matches_and_analysis/search_stats.py timed games/ab_1
python experiment_log/matches_and_analysis/search_stats.py pruning games/ab_1
python experiment_log/matches_and_analysis/search_stats.py setups games/ab_1
```

- `timed` searches every move of the final agent in 100 games at the real time limit. It reports the depth reached, how many moves were looked at and searched, and how this changes over the game (Sections 3.2 and 3.3). This takes about two and a half hours. Add a number at the end to use fewer games, for example `timed games/ab_1 10`.
- `pruning` searches 100 positions (every 10th move of the final agent, game by game) to a fixed depth with no time limit. It compares plain minimax, full-width alpha-beta and our selective search (Table 3). This takes about half an hour. Add a number at the end to use fewer positions.
- `setups` splits the results by removed piece, obstacle position and seat (Table 4). You can give it several folders at once.

The games that produced our match results are saved in `recorded/`, and you can analyse those too by giving a folder name, for example `timed dataset400_vs_ab_3`. To play the `dataset400_*` games again: `python experiment_log/matches_and_analysis/run_matches.py run dataset400`.

## Analysing the self-play games

Our evaluation weights come from games our MCTS agent played against itself. Those games are in `selfplay/data/`. This counts the feature gaps behind the weights (Table 1) and how the decisive games were won:

```
cd experiment_log/matches_and_analysis/selfplay
python selfplay_stats.py data/corrected_cpu.jsonl data/corrected_gpu.jsonl
```

Use `data/first_cpu.jsonl data/first_gpu.jsonl` instead for AB-4's weights, which came from our first games, before we fixed the MCTS. This takes a few seconds and needs no extra packages.

To play new self-play games and count those instead:

```
cd experiment_log/matches_and_analysis/selfplay
python mcts_selfplay.py --games 200 --workers 8
python selfplay_stats.py gg_selfplay_v2/games.jsonl
```

These games take a while: each one runs a full MCTS search on every move. `mcts_selfplay_gpu.py` is the GPU version that we ran on Google Colab. It needs PyTorch and a GPU.
