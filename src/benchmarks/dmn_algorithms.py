"""Registry of the algorithms: name -> (function, stochastic?)."""
from .dmn_alns import run_alns
from .dmn_common import RunContext, RunResult, nearest_neighbor
from .dmn_encoding import Problem
from .dmn_ga import run_ga
from .dmn_hybrid import run_hybrid
from .dmn_lkh import run_lkh
from .dmn_ts import run_ts


def run_nn(prob: Problem, seed: int, time_limit: float, stop_value=None,
           max_evals=None, **kw) -> RunResult:
    """Nearest Neighbor baseline (deterministic; also the start of GA / TS / ALNS)."""
    ctx = RunContext(prob, 0, 1e9)
    nearest_neighbor(prob, ctx)
    ctx.iterations = 1
    return ctx.result("NN")


ALGORITHMS = {
    "NN": (run_nn, False),
    "GA": (run_ga, True),
    "TS": (run_ts, True),
    "HYBRID": (run_hybrid, True),
    "ALNS": (run_alns, True),
    "LKH": (run_lkh, False),
}
DEFAULT_ALGORITHMS = ["GA", "TS", "HYBRID", "ALNS", "LKH"]


def run_algorithm(name: str, prob: Problem, seed: int, time_limit: float, **options) -> RunResult:
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name}; choose from {sorted(ALGORITHMS)}")
    func, _ = ALGORITHMS[name]
    return func(prob, seed, time_limit, **options)


def is_stochastic(name: str) -> bool:
    return ALGORITHMS[name][1]
