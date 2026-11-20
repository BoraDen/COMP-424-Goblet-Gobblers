"""Alpha-beta, full width, evaluation E3, never searching more than 2 plies ahead."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.evaluations import e3


@register_agent("student_agent")
class AlphaBetaE3Depth2(AlphaBetaAgent):
    evaluate = staticmethod(e3)
    max_depth = 2
