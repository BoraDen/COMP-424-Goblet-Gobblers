# Results behind the report

The results reported in the draft and where each one comes from, in the draft's order. To replay them, see [REPLAY.md](REPLAY.md).

## Agents (`experiment_log/agents/`)

- AB-5-K10F4, the final agent: `agents/student_agent.py`.
- AB-1: `ab_1.py`. Line values 1 / 10 / 100, halved per coverable piece, opponent three ×10, plus free material.
- AB-2: `ab_2.py`. 5 points per top piece for every obstacle-free line through its square.
- AB-3: `ab_3.py`. n^2 per open line, where an open line has no obstacle and none of the opponent's top pieces.
- AB-3-K10F4: `ab_3_k10f4.py`. AB-3's evaluation with the final agent's search.
- AB-4: `ab_4.py`. Section 2.4's features with the weights from the first (uncorrected) self-play games.
- AB-4-K10F4: `ab_4_k10f4.py`. AB-4's evaluation with the final agent's search, which was our previous submission.
- AB-5: `ab_5.py`. The final agent's evaluation at full width.
- AB-5-K10F0: `ab_5_k10f0.py`. The final agent with no forcing moves.
- AB-5-K15F4: `ab_5_k15f4.py`. The final agent with k = 15.
- MCTS (random playouts): `mcts_random.py`.
- MCTS (rule-based playouts): `mcts_rule_based.py`. Rule-based playouts plus MCTS-Solver.
- All AB-X agents share `alpha_beta.py` (search) and `evaluations.py`.
- The "-K10F4" agents use exactly the final agent's search: 10 best + up to 4 forcing moves, depth-3 start, partial-iteration move.
- The course's new baselines are `agents/alphabeta_agent.py` (alpha-beta baseline) and `agents/mcts_agent.py` (MCTS baseline).

## Self-play (`selfplay/`)

- The data is MCTS-vs-MCTS games, judged only by the search's own playouts (no learned model).
  - `data/corrected_cpu.jsonl`: 1,000 corrected games, played locally, 1,500 iterations per move.
  - `data/corrected_gpu.jsonl`: 1,000 corrected games, played on Google Colab (GPU).
  - `data/first_cpu.jsonl` and `data/first_gpu.jsonl`: the 2,000 games from before the immediate-win fix (AB-4's weights).
- `mcts_selfplay.py` (CPU) and `mcts_selfplay_gpu.py` (GPU, PyTorch) generate the games.
  - These are the scripts our Colab notebooks wrote out and ran; the notebooks only mounted Google Drive and called them. They also run locally.
  - Both include the immediate-win fix, so they cannot regenerate the first, uncorrected games.
- `selfplay_stats.py` counts the feature gaps and the decisive-game patterns.

## Recorded games (`recorded/`)

- One folder per match. Each `.txt` file is the simulator output of one seat-swapped pair, and the `.jsonl` file with the same name holds its moves.
- Agent names inside the files are the old experiment names:
  - `ab_g3_fast` and `student_agent` = AB-5-K10F4 (`ab_g3_fast` is the experiment copy of the final agent: same search and evaluation)
  - `ab_h` = AB-1, `ab_e0` = AB-2, `ab_s2_k10_f4` = AB-3-K10F4, `ab_g2_fast` = AB-4-K10F4, `ab_g3` = AB-5
  - `ab_g3_fast_k10_f0` = AB-5-K10F0, `ab_g3_fast_k15_f4` = AB-5-K15F4
- The `dataset400_*`, `ab_5_k10f4_vs_alphabeta_agent` and `ab_5_k10f4_vs_mcts_agent` folders use the current names (`student_agent`, `experiment_log/agents/ab_3`, `agents/alphabeta_agent`, ...).

## Protocol

- Seat-swapped pairs: each starting setup (obstacle square and removed piece) is played twice, with the seats swapped.
- AB-5-K10F4 and the AB-X agents use 1.85 s per move. Our own MCTS agents use 1.5 s per move.
- W/D/L is from the first-named agent's side. Score = (W + 0.5 D) / games.

## Section 2.4 and Table 1: feature gaps (`selfplay_stats.py`, 2,000 corrected games)

- Games: 428 player-1 wins, 391 player-2 wins, 1,181 draws.
- Gap = mover's mean result when ahead − when behind, in percentage points (win 1, draw 0.5, loss 0).
- Threes count every position. The other features count only positions with equal threes and no immediate opponent win.
- Each line below gives the gap, then the mover's mean result when ahead vs when behind on that feature, then the weight.
- Live three: +13.48 (53.36% vs 39.88%), weight 13.
- Live two: +3.22 (50.43% vs 47.21%), weight 3.
- Live one: −0.81 (48.71% vs 49.52%), weight −1.
- Corner: +2.53 (50.22% vs 47.69%), weight 3.
- Centre: +2.37 (50.14% vs 47.77%), weight 2.
- Buried piece: −9.58 (44.30% vs 53.88%), weight −10.
- Large in reserve: −7.64 (45.82% vs 53.46%), weight −8.
- Strong three, proxy (two or more threat squares vs exactly one): +32.46 (85.49% vs 53.03%), weight 32. The 85.49% is 442.0 points in 517 positions.
- Opponent can win at once: mover's mean result 0.0 in 782 positions, weight −1000 (chosen).
- Left out of AB-5 because they recount pieces already counted: free material +9.00 (53.62% vs 44.62%), coverable pieces +6.64 (52.08% vs 45.44%).

## Section 2.4: decisive self-play games (`selfplay_stats.py`, 2,000 corrected games)

- 819 decisive games: 375 forks, 298 unstoppable single threats, 109 missed blocks, 37 uncovering.
- Of the 336 forks with exactly two winning squares, the lines cross in 300, on the winner's large piece in 263 (88%).
- In 2 of the 298 unstoppable single threats, the loser still had a large piece in reserve.
- The CPU half alone (1,000 games): 414 decisive, 175 forks, 151 unstoppable, 71 missed, 17 uncovering, 124 of 141 crossings on the winner's large piece.

## Section 3.1: AB-4's weights (`selfplay_stats.py` on the first, uncorrected games)

- 2,000 games, no draws.
- With no draws, the mean result is the win rate. Same format as Table 1:
  - Live three: +58.67 (69.48% vs 10.80%), weight 60.
  - Live two: +25.09 (58.73% vs 33.64%), weight 25.
  - Live one: +9.53 (52.74% vs 43.21%), weight 10.
  - Corner: +9.98 (51.53% vs 41.54%), weight 10.
  - Centre: +9.46 (51.33% vs 41.88%), weight 9.
  - Buried piece: −11.82 (39.88% vs 51.69%), weight −12.
  - Large in reserve: −10.16 (42.33% vs 52.48%), weight −10.
  - Left out: free material +11.42 (51.56% vs 40.14%), coverable pieces +11.96 (52.49% vs 40.54%).
- AB-4's strong-three bonus of 60 came from our log of the CPU half of the corrected games, counting wins only: 72% of positions with two or more threat squares were won, against 13% with one. `selfplay_stats.py` reports mean results with draws as 0.5 instead, so it does not print these two rates.

## Table 2: results for AB-5-K10F4

- All 100 games per opponent unless stated, 0 strikes or forfeits for either side.
- vs random: 100 / 0 / 0, 100%, wins as P1 / P2 50 / 50, move time mean 1.57 s, max 1.86 s. Strict mode, Linux.
- vs greedy: 100 / 0 / 0, 100%, 50 / 50, mean 1.65 s, max 1.86 s. Strict mode, Linux.
- vs the alpha-beta baseline: 42 / 58 / 0, 71.0%, 21 / 21, mean 1.74 s, max 1.86 s. Strict mode, Linux.
- vs the MCTS baseline: 86 / 13 / 1, 92.5%, 44 / 42, mean 1.66 s, max 1.86 s. Strict mode, Linux.
- vs AB-3: 200 games, 63 / 137 / 0, 65.8%, wins as P1 / P2 29 / 34, mean 1.73 s, max 1.86 s. Linux. Games in `recorded/dataset400_vs_ab_3`.
- The seven variants, on the same 50 starting setups, Linux, slowest move 1.86 s:
  - vs AB-1: 11 / 89 / 0, 55.5%, wins as P1 / P2 6 / 5.
  - vs AB-2: 14 / 86 / 0, 57.0%, 8 / 6.
  - vs AB-3-K10F4: 24 / 75 / 1, 61.5%, 10 / 14.
  - vs AB-4-K10F4: 6 / 93 / 1, 52.5%, 2 / 4.
  - vs AB-5: 9 / 89 / 2, 53.5%, 5 / 4.
  - vs AB-5-K10F0: 3 / 97 / 0, 51.5%, 0 / 3.
  - vs AB-5-K15F4: 2 / 97 / 1, 50.5%, 1 / 1.
  - Total: 69 / 626 / 5, wins as P1 / P2 32 / 37, a 9.9% win rate and 54.6% score over 700 games.

## Section 3.1: MCTS tests

- MCTS (random playouts) vs greedy: 20 games, 1 / 7 / 12, 22.5%. 1.5 s per move, Linux.
- MCTS (rule-based playouts) vs greedy: 20 games, 5 / 13 / 2, 57.5%. Same setup.
- MCTS (rule-based playouts) vs AB-3: 120 games, 0 / 26 / 94, 10.8%. 1.5 s per move. These games are not in `recorded/`.

## Section 3.2 and Figure 1: search depth and breadth (`search_stats.py timed`)

- Every AB-5-K10F4 move in the first 100 games of `recorded/dataset400_vs_ab_3`, searched again at 1.85 s: 4,032 positions.
- Completed depth: mean 4.85, median 5, max 7.
- Figure 1, depth distribution (plies: positions): 0: 34, 1: 29, 2: 37, 3: 87, 4: 667, 5: 2,605, 6: 519, 7: 54. Depth 4 or 5: 81.2%.
- The last iteration ran out of time in 91% of moves, with 15% of root moves already searched one ply deeper on average.
- Root: 45.2 legal moves. Inner nodes: 40.1 legal, 12.3 kept (10 best + 2.3 forcing), 3.6 searched. 4,146 nodes per move.

## Table 3: pruning (`search_stats.py pruning`)

- 100 positions (every 10th AB-5-K10F4 move) from the first 13 games of `recorded/dataset400_vs_ab_3`, fixed depth, no time limit.
- Each line: mean nodes expanded, mean positions evaluated, same move as full-width alpha-beta at that depth.
- Minimax, full width, depth 3: 1,758, 80,834, 100%.
- Alpha-beta, full width, depth 3: 166, 7,309, 100%.
- Alpha-beta, k = 10, f = 4, depth 3: 116, 4,942, 96%.
- Alpha-beta, full width, depth 5: 7,376, 333,522, 100%.
- Alpha-beta, k = 10, f = 4, depth 5: 2,071, 88,705, 62%.
- Full-width alpha-beta returned the minimax value on all 100 positions and expanded 91% fewer nodes than minimax at depth 3. The selective search expanded 30% fewer nodes than full-width alpha-beta at depth 3 and 72% fewer at depth 5.

## Section 3.3: the earlier 400-game set

- AB-5-K10F4 vs AB-3, AB-3-K10F4 and AB-4. These games are not in `recorded/`.
- Total: 26 / 373 / 1, 53.13%, wins as P1 / P2 17 / 9.

## Table 4: the earlier 400-game set by starting setup (`search_stats.py setups`)

- Each line: games, W / D / L, score, mean game length in plies.
- Large removed: 128, 23 / 104 / 1, 58.6%, 90.7.
- Medium removed: 138, 3 / 135 / 0, 51.1%, 98.5.
- Small removed: 134, 0 / 134 / 0, 50.0%, 100.0.
- Edge obstacle (not a corner): 196, 22 / 173 / 1, 55.4%, 93.8.
- Central obstacle: 120, 3 / 117 / 0, 51.3%, 98.8.
- Corner obstacle: 84, 1 / 83 / 0, 50.6%, 99.5.

## Section 3.3: by game phase (`search_stats.py timed`)

- From an earlier timed run (1,801 positions from 40 games). These games are not in `recorded/`.
- Mean completed depth: opening (plies 0-19) 4.38, middle (20-59) 4.48, late (60-99) 4.41.
- Inner nodes, opening vs late: 46.8 vs 39.0 legal moves, 1.7 vs 2.3 forcing moves added.
