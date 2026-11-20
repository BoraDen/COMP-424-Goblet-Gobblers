"""Alpha-beta, full width, evaluation E0."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.evaluations import e0


@register_agent("student_agent")
class AlphaBetaE0(AlphaBetaAgent):
    evaluate = staticmethod(e0)
