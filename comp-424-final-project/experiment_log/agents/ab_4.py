"""AB-4: alpha-beta, full width, evaluation AB-4 (old name G2)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab4


@register_agent("student_agent")
class AB4(AlphaBetaAgent):
    evaluate = staticmethod(ab4)
