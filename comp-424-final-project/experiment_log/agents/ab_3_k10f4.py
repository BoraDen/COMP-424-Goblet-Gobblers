"""AB-3-K10F4: evaluation AB-3 with the final agent's search (10 best moves + up to 4 forcing moves)."""
from store import register_agent
from experiment_log.agents.alpha_beta import AlphaBetaAgent
from experiment_log.agents.evaluations import ab3


@register_agent("student_agent")
class AB3K10F4(AlphaBetaAgent):
    evaluate = staticmethod(ab3)
    k = 10
    forcing = True
    extra_forcing = 4
    start_depth = 3
    use_partial = True
