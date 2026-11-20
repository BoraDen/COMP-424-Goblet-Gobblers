"""Data generation and training for the learned evaluations. Run from the repo root:

    python experiments/learned/train.py gen   N_GAMES [WORKERS]   # self-play -> data/part_*.npz
    python experiments/learned/train.py train                      # fits models A, B, C -> weights.py

Model A: linear + tanh output.  B: 32 tanh hidden units.  C: 32 ReLU hidden units. Same features.
Not allowed under the course rules (no trained models); kept as a record of what was tried.

Target for a position (from the view of the player who just moved):
    OUTCOME_W * game result (+1/0/-1) + (1 - OUTCOME_W) * tanh(depth-3 search value / VALUE_SCALE)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import constants                                   # noqa: E402
from helpers import (new_game, get_valid_moves, execute_move, check_winner,   # noqa: E402
                     random_move)
from experiments.board import top_pieces                        # noqa: E402
from experiments.learned.features import features, N_FEATURES   # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
OUTCOME_W = 0.5
VALUE_SCALE = 1000.0
OUT_SCALE = 1000.0                                 # engine score = OUT_SCALE * network output
LABEL_DEPTH = 3
SAMPLES_PER_GAME = 6
FUNCTION_NAMES = {"A": "learned_linear", "B": "learned_tanh", "C": "learned_relu"}


def load_engine():
    """The alpha-beta agent with the hand-written evaluation E3, used to play and label games."""
    from experiments.alpha_beta import AlphaBetaAgent
    from experiments.evaluations import e3

    class Labeler(AlphaBetaAgent):
        evaluate = staticmethod(e3)
    return Labeler


def make_agent(cls, depth):
    agent = cls()
    agent.max_depth, agent.time_limit = depth, 60.0   # depth-limited, never time-limited
    return agent


def step_at(agent, board, reserves, player, ply):
    """Ask `agent` for a move at a given ply (the agent counts plies from its own call number)."""
    agent.calls = (ply - (player - 1)) // 2
    return agent.step(board.copy(), reserves.copy(), player, 3 - player)


def play_game(seed, cls, labeler):
    """Self-play one game with weak, noisy agents; return labeled samples as a list of tuples
    (board, reserves, me, search_value_for_me, outcome_for_me)."""
    rng = np.random.default_rng(seed)
    board, reserves, _, _ = new_game(seed)
    depths = {1: int(rng.integers(1, 3)), 2: int(rng.integers(1, 3))}
    eps = float(rng.choice([0.05, 0.2]))
    agents = {1: make_agent(cls, depths[1]), 2: make_agent(cls, depths[2])}
    opening = int(rng.integers(2, 7))
    history, winner, player = [], 0, 1
    for ply in range(constants.MAX_PLIES):
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            winner = 3 - player
            break
        if ply < opening or rng.random() < eps:
            mv = moves[int(rng.integers(len(moves)))]
        else:
            mv = step_at(agents[player], board, reserves, player, ply)
        execute_move(board, reserves, player, mv)
        w = check_winner(board, player)
        if w:
            winner = w
            break
        history.append((board.copy(), reserves.copy(), player, ply))
        player = 3 - player
    candidates = [h for h in history if h[3] >= opening]
    picks = rng.choice(len(candidates), size=min(SAMPLES_PER_GAME, len(candidates)), replace=False) if candidates else []
    out = []
    for i in picks:
        b, r, me, ply = candidates[i]
        step_at(labeler, b, r, 3 - me, ply + 1)         # opponent of `me` is to move
        value_me = -labeler.last_value
        outcome = 0.0 if winner == 0 else (1.0 if winner == me else -1.0)
        out.append((b, r, me, value_me, outcome))
    return out


def gen_worker(args):
    first_seed, n_games, path = args
    cls = load_engine()
    labeler = make_agent(cls, LABEL_DEPTH)
    rows = []
    for seed in range(first_seed, first_seed + n_games):
        for sample in play_game(seed, cls, labeler):
            rows.append((seed,) + sample)
    np.savez(path, game=np.array([r[0] for r in rows]), boards=np.array([r[1] for r in rows]),
             reserves=np.array([r[2] for r in rows]), me=np.array([r[3] for r in rows]),
             value=np.array([r[4] for r in rows]), outcome=np.array([r[5] for r in rows]))
    return len(rows)


def gen(n_games, workers):
    os.makedirs(DATA_DIR, exist_ok=True)
    per = n_games // workers
    jobs = [(100_000 + i * per, per, os.path.join(DATA_DIR, f"part_{i:02d}.npz")) for i in range(workers)]
    t = time.perf_counter()
    with Pool(workers) as pool:
        counts = pool.map(gen_worker, jobs)
    print(f"{sum(counts)} positions from {per * workers} games in {time.perf_counter() - t:.0f}s")


# ---------------------------------------------------------------- training

def load_data():
    parts = [np.load(os.path.join(DATA_DIR, f)) for f in sorted(os.listdir(DATA_DIR)) if f.endswith(".npz")]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    X = np.zeros((len(cat["me"]), N_FEATURES))
    for me in (1, 2):
        sel = cat["me"] == me
        owners, sizes = top_pieces(cat["boards"][sel])
        X[sel] = features(cat["boards"][sel], cat["reserves"][sel], owners, sizes, me)
    y = OUTCOME_W * cat["outcome"] + (1 - OUTCOME_W) * np.tanh(cat["value"] / VALUE_SCALE)
    return X, y, cat["game"], cat


def split_by_game(games, rng):
    """80/10/10 train/val/test by game id, so positions of one game never straddle a split."""
    ids = rng.permutation(np.unique(games))
    n = len(ids)
    parts = {"train": ids[:int(.8 * n)], "val": ids[int(.8 * n):int(.9 * n)], "test": ids[int(.9 * n):]}
    return {k: np.isin(games, v) for k, v in parts.items()}


def init_net(hidden, rng):
    """Weights for N_FEATURES -> hidden -> 1 (or -> 1 when hidden == 0)."""
    sizes = [N_FEATURES] + ([hidden] if hidden else []) + [1]
    return [[rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)] for a, b in zip(sizes[:-1], sizes[1:])]


ACTS = {"tanh": (np.tanh, lambda h: 1 - h ** 2),                          # derivative from the output
        "relu": (lambda z: np.maximum(z, 0), lambda h: (h > 0).astype(float))}


def forward(net, X, act):
    hs = [X]
    for W, b in net[:-1]:
        hs.append(ACTS[act][0](hs[-1] @ W + b))
    hs.append(np.tanh(hs[-1] @ net[-1][0] + net[-1][1]))
    return hs


def grads(net, hs, y, act):
    out = hs[-1][:, 0]
    delta = (2 * (out - y) / len(y) * (1 - out ** 2))[:, None]
    g = []
    for i in range(len(net) - 1, -1, -1):
        g.append((hs[i].T @ delta, delta.sum(axis=0)))
        if i:
            delta = (delta @ net[i][0].T) * ACTS[act][1](hs[i])
    return g[::-1]


def train_model(name, hidden, act, data, seed=0):
    """Adam on MSE, batch 256, early stopping on validation loss. Returns (best net, losses)."""
    rng = np.random.default_rng(seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data
    net = init_net(hidden, rng)
    m = [[np.zeros_like(p) for p in layer] for layer in net]
    v = [[np.zeros_like(p) for p in layer] for layer in net]
    best, best_val, bad, step = None, np.inf, 0, 0
    for epoch in range(300):
        order = rng.permutation(len(ytr))
        for s in range(0, len(order), 256):
            idx = order[s:s + 256]
            step += 1
            for li, gl in enumerate(grads(net, forward(net, Xtr[idx], act), ytr[idx], act)):
                for pi, g in enumerate(gl):
                    m[li][pi] = 0.9 * m[li][pi] + 0.1 * g
                    v[li][pi] = 0.999 * v[li][pi] + 0.001 * g * g
                    net[li][pi] -= 3e-3 * (m[li][pi] / (1 - 0.9 ** step)) / (np.sqrt(v[li][pi] / (1 - 0.999 ** step)) + 1e-8)
        val = np.mean((forward(net, Xva, act)[-1][:, 0] - yva) ** 2)
        if val < best_val - 1e-6:
            best, best_val, bad = [[p.copy() for p in layer] for layer in net], val, 0
        else:
            bad += 1
            if bad >= 15:
                break
    mse = lambda X, y: float(np.mean((forward(best, X, act)[-1][:, 0] - y) ** 2))
    return best, {"epochs": epoch + 1, "train": mse(Xtr, ytr), "val": mse(Xva, yva), "test": mse(Xte, yte)}


def fmt(a):
    return np.array2string(np.round(a, 5), separator=", ", threshold=10 ** 9, max_line_width=110, floatmode="maxprec")


def write_weights(models, mean, std):
    lines = ['"""Weights of the learned evaluations, written by train.py (do not edit by hand).',
             'A: linear. B: 32 tanh hidden units. C: 32 ReLU hidden units. All use features.py.',
             'Not allowed under the course rules (no trained models); kept as a record of what was tried."""',
             "import numpy as np", "", "from experiments.learned.features import features", "",
             f"OUT_SCALE = {OUT_SCALE}", f"FEATURE_MEAN = np.array({fmt(mean)})", f"FEATURE_STD = np.array({fmt(std)})", ""]
    for name, (net, act) in models.items():
        for i, (W, b) in enumerate(net):
            lines += [f"{name}_W{i + 1} = np.array({fmt(W)})", f"{name}_B{i + 1} = np.array({fmt(b)})"]
        lines.append("")
        body = "X = (features(boards, reserves, owners, sizes, me) - FEATURE_MEAN) / FEATURE_STD\n"
        if len(net) == 2:
            body += f"    X = {'np.tanh' if act == 'tanh' else 'np.maximum(0, '}(X @ {name}_W1 + {name}_B1{'' if act == 'tanh' else ')'})\n"
        last = len(net)
        body += f"    return OUT_SCALE * np.tanh(X @ {name}_W{last} + {name}_B{last})[:, 0]"
        lines += [f"def {FUNCTION_NAMES[name]}(boards, reserves, owners, sizes, me):",
                  f'    """Learned evaluation {name} ({"linear" if len(net) == 1 else act + " hidden layer"}): score for `me`, who just moved."""',
                  "    " + body, "", ""]
    with open(os.path.join(HERE, "weights.py"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def train():
    X, y, games, _ = load_data()
    masks = split_by_game(games, np.random.default_rng(0))
    mean, std = X[masks["train"]].mean(axis=0), np.maximum(X[masks["train"]].std(axis=0), 1e-3)   # floor: constant features, and 5-decimal export
    Z = (X - mean) / std
    data = [(Z[masks[k]], y[masks[k]]) for k in ("train", "val", "test")]
    print(f"{len(y)} positions, {len(np.unique(games))} games; train/val/test = "
          f"{masks['train'].sum()}/{masks['val'].sum()}/{masks['test'].sum()}; "
          f"outcome mix W/D/L-ish: target mean {y.mean():.3f}, std {y.std():.3f}")
    print(f"baseline (predict train mean) test MSE: {np.mean((data[2][1] - data[0][1].mean()) ** 2):.4f}")
    models = {}
    for name, hidden, act in (("A", 0, "tanh"), ("B", 32, "tanh"), ("C", 32, "relu")):
        net, res = train_model(name, hidden, act, data)
        print(f"model {name}: epochs {res['epochs']}  MSE train {res['train']:.4f}  val {res['val']:.4f}  test {res['test']:.4f}")
        models[name] = (net, act)
    write_weights(models, mean, std)
    print("wrote", os.path.join(HERE, "weights.py"))


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else:
        train()
