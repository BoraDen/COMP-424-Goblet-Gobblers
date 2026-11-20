"""Alpha-beta, evaluation E3; deeper nodes only search their 10 best moves."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.evaluations import e3


@register_agent("student_agent")
class AlphaBetaE3K10(AlphaBetaAgent):
    evaluate = staticmethod(e3)
    k = 10
