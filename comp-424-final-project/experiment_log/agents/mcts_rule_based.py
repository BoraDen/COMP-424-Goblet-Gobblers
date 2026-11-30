"""MCTS (UCT) with rule-based playouts (win if possible, else block, else random) and MCTS-Solver (Table 6)."""
from store import register_agent
from experiment_log.agents.mcts import MCTSAgent


@register_agent("student_agent")
class MCTSRuleBased(MCTSAgent):
    rules = True
    solver = True
