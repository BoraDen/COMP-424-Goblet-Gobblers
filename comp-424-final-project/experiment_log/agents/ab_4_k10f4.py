"""AB-4-K10F4: evaluation AB-4 with the final agent's search (old name G2 fast; our previous submission)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab4


@register_agent("student_agent")
class AB4K10F4(AlphaBetaAgent):
    evaluate = staticmethod(ab4)
    k = 10
    forcing = True
    extra_forcing = 4
    start_depth = 3
    use_partial = True
