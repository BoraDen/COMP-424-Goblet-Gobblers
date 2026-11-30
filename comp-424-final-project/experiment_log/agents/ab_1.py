"""AB-1: alpha-beta, full width, evaluation AB-1 (old name H)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab1


@register_agent("student_agent")
class AB1(AlphaBetaAgent):
    evaluate = staticmethod(ab1)
