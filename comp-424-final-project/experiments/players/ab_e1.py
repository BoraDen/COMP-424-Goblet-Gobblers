"""Alpha-beta, full width, evaluation E1."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.evaluations import e1


@register_agent("student_agent")
class AlphaBetaE1(AlphaBetaAgent):
    evaluate = staticmethod(e1)
