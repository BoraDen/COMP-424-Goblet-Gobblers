"""AB-5-K10F0: the final agent without forcing moves (10 best moves only)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab5


@register_agent("student_agent")
class AB5K10F0(AlphaBetaAgent):
    evaluate = staticmethod(ab5)
    k = 10
    forcing = True
    extra_forcing = 0
    start_depth = 3
    use_partial = True
