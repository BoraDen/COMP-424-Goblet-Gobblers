"""Alpha-beta, full width, learned evaluation with a ReLU hidden layer (model C).
Uses a trained model, which the course no longer allows; kept as a record of what was tried."""
from store import register_agent
from experiments.alpha_beta import AlphaBetaAgent
from experiments.learned.weights import learned_relu


@register_agent("student_agent")
class AlphaBetaLearnedRelu(AlphaBetaAgent):
    evaluate = staticmethod(learned_relu)
