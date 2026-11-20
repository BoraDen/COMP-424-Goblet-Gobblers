# Questions

## Rules and setup:

- RULES: The game is played on a 4x4 board with one blocked square (the obstacle). Each player starts with three small, three medium and three large pieces, minus one piece of a size that is removed at random. On your turn you either place a piece from your reserve or move one of your own top pieces somewhere else on the board. A piece can go on an empty square or on top of a smaller piece (yours or the opponent's), but never on the obstacle. Only the top piece of a stack counts.

- WIN CONDITIONS: You win by having your top pieces fill a full line of 4 (a row, a column or a diagonal). If nobody has won after 100 turns, it's a draw. A player with no legal move loses.

- UNCOVERING: When you lift a piece, whatever was under it shows again. If that uncovers a line for the opponent, the opponent wins, even if your move also makes a line for you. The opponent's line is always checked first.

- COMMANDS WE HAVE RUN:
```bash
python simulator.py --player_1 student_agent --player_2 random_agent --autoplay --autoplay_runs 100
python simulator.py --player_1 human_agent --player_2 student_agent --display
python validate_submission.py agents/student_agent.py
python experiments/match.py experiments/players/ab_e0.py experiments/players/ab_e1.py 20 40000
docker build -t gg-linux docker
bash docker/gg.sh python validate_submission.py agents/student_agent.py
```

## High-level idea:

Alpha-beta search with iterative deepening, plus a hand-written evaluation function (E3). The evaluation looks at lines that can still be won, how close each one is to complete, whose turn it is, how many pieces each player still has in reserve, and how many pieces are buried. Deeper in the tree we only search the 10 best-looking moves plus up to 4 "forcing" moves (moves that make or block a three-in-a-line threat), so we get further in the same time.

## Course concepts and other resources:

- Minimax with alpha-beta pruning: It's a two-player, zero-sum game with perfect information, which is exactly what minimax is for. Pruning lets us look deeper in 2s.
- Iterative deepening: We always have a finished answer ready when time runs out, and the best move from the last depth is searched first, which makes pruning better.
- Beam Search
- Heuristic evaluation: We score positions at the iterative deepening depth since the game tree is to large to fully explore in 2s.
- Move ordering and beam search: To cut down the branching factor.
- MCTS: We tried it with random playouts. It was much weaker than alpha-beta.

Outside resources: Docker to copy the Linux environment setup.

## Time and memory limits:

- TERMINATION CONDITIONS: Deadline of about 1.85s at the start of `step()` and check it at every node. When time is up, we play the best move from the last depth.
- Late or illegal moves: a late or illegal move counts as a strike. When that happens, a random legal move is played for us. The game is automatically lost at four strikes. Any move over 10s, or crash, loses the game.
- Could a better approach need more than 2s: Yes. A simulation method like MCTS. Given much more time per move, MCTS would keep improving towards a more accurate estimate of each position. A deeper search would also help.

## Code structure and testing:

- AGENT STRUCTURE: The agent structure is in one file. At the top are the imports and global variables. The `StudentAgent` class (with `step`, `evaluate`, `search`) and helper functions (move generation, making and undoing moves, threat detection).
- Testing: We check that agents pass `validate_submission.py` in the Docker Linux container. We also play games against `random_agent`, `greedy_agent`, and candidate agents.
- Knowing a version is stronger: We play matches of seat-swapped pairs (same start, both sides) with fixed seeds, and log the results in `experiments/METRICS.md`. We compare wins and losses (with enough games) to nominate a winner.

## Work plan:

- Split, Milestone, etc: ...
- Hardest part: I would say that the hardest part is telling the difference between agent performance when most of the games end up in a draw. The time constraint of 2s also makes it difficult to implement different game playing approaches.
