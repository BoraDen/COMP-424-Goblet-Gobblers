"""AB-3: alpha-beta, full width, evaluation AB-3 (old name S2)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab3


@register_agent("student_agent")
class AB3(AlphaBetaAgent):
    evaluate = staticmethod(ab3)
