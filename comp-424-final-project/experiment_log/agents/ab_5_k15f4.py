"""AB-5-K15F4: the final agent with a wider beam (15 best moves + up to 4 forcing moves)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab5


@register_agent("student_agent")
class AB5K15F4(AlphaBetaAgent):
    evaluate = staticmethod(ab5)
    k = 15
    forcing = True
    extra_forcing = 4
    start_depth = 3
    use_partial = True
