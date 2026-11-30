"""MCTS (UCT) with random playouts (Table 6)."""
from store import register_agent
from experiment_log.agents.mcts import MCTSAgent


@register_agent("student_agent")
class MCTSRandom(MCTSAgent):
    rules = False
    solver = False
