"""AB-2: alpha-beta, full width, evaluation AB-2 (old name E0)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab2


@register_agent("student_agent")
class AB2(AlphaBetaAgent):
    evaluate = staticmethod(ab2)
