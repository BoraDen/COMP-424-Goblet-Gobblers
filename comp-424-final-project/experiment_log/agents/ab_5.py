"""AB-5: alpha-beta, full width, evaluation AB-5 (old name G3). The final agent's evaluation."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab5


@register_agent("student_agent")
class AB5(AlphaBetaAgent):
    evaluate = staticmethod(ab5)
