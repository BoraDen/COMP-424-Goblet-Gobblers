DO NOT submit anything here as this is for testing and comparing agent candidates.

# Agents:

- `alpha_beta.py`: The alpha-beta search engine (iterative deepening, moves sorted by score). Settings: full width or k best moves, forcing moves, depth limit, time per move.

- `evaluations.py`: Evaluations E1, E2, E3.
- `board.py`: Board helper functions.
- `players/`: All agent candidates (mcts, alpha beta agents, alpha beta with learned evals)
- `learned/`: Learned evaluations: `features.py`, `weights.py`, `train.py` and the training data `data/`.
- `match.py`: Plays a match of seat-swapped pairs between two agents. Prints W / D / L, move times and strikes.
- `METRICS.md`: Results of the matches between agents (keep track of your matches here please)

Note: Learned evaluations do not seem to be allowed from the ed discussion post on discord.
