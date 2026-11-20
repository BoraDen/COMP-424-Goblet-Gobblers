"""Alpha-beta, full width, learned linear evaluation (model A).
Uses a trained model, which the course no longer allows; kept as a record of what was tried."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.learned.weights import learned_linear


@register_agent("student_agent")
class AlphaBetaLearnedLinear(AlphaBetaAgent):
    evaluate = staticmethod(learned_linear)
