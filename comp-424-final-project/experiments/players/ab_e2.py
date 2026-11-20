"""Alpha-beta, full width, evaluation E2."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.evaluations import e2


@register_agent("student_agent")
class AlphaBetaE2(AlphaBetaAgent):
    evaluate = staticmethod(e2)
