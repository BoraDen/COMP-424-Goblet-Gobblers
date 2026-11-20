"""Alpha-beta, full width, learned evaluation with a tanh hidden layer (model B).
Uses a trained model, which the course no longer allows; kept as a record of what was tried."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.learned.weights import learned_tanh


@register_agent("student_agent")
class AlphaBetaLearnedTanh(AlphaBetaAgent):
    evaluate = staticmethod(learned_tanh)
