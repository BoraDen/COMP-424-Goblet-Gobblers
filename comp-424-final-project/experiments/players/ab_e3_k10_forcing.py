"""Alpha-beta, evaluation E3; deeper nodes search their 10 best moves plus up to 4 forcing moves.
Same agent as agents/student_agent.py."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.evaluations import e3


@register_agent("student_agent")
class AlphaBetaE3K10Forcing(AlphaBetaAgent):
    evaluate = staticmethod(e3)
    k = 10
    forcing = True
