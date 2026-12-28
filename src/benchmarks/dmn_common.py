"""Shared infrastructure for all algorithms: run context (RNG, clock, counters, best
solution, convergence), result record, genetic/local-search operators and the Nearest
Neighbor construction heuristic. Every algorithm evaluates through RunContext.evaluate,
i.e. through the SAME decoder, feasibility checks and evaluator."""
import math
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .dmn_encoding import Chromosome, DecodeStats, Problem, evaluate_chromosome
from .dmn_feasibility import evaluate_checked
from .dmn_solution import DMNSolution


@dataclass
class RunResult:
    algorithm: str
    best_solution: DMNSolution
    best_makespan: float
    runtime: float
    evaluations: int
    iterations: int
    clean_decodes: int
    overlap_repairs: int
    endurance_repairs: int
    convergence: List[Tuple[float, float]]
    final_feasible: bool
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def feasibility_rate(self) -> float:
        """Share of candidate solutions that were feasible WITHOUT any repair."""
        return self.clean_decodes / self.evaluations if self.evaluations else 1.0


class RunContext:
    """One run: RNG, wall-clock budget, counters, global best and convergence log."""

    def __init__(self, prob: Problem, seed: int, time_limit: float,
                 stop_value: Optional[float] = None, max_evals: Optional[int] = None):
        self.prob = prob
        self.seed = seed
        self.rng = random.Random(seed)
        self.time_limit = float(time_limit)
        self.stop_value = stop_value          # optional: stop once this value is reached
        self.max_evals = max_evals            # optional: evaluation budget (exact replication)
        self.t0 = time.perf_counter()
        self.evaluations = 0
        self.iterations = 0
        self.clean = 0
        self.overlap = 0
        self.endurance = 0
        self.best_val = math.inf
        self.best_sol: Optional[DMNSolution] = None
        self.convergence: List[Tuple[float, float]] = []
        self.component = "main"
        self.evals_by_component: Dict[str, int] = {}
        self.last_solution: Optional[DMNSolution] = None   # solution of the last evaluation

    # ---- clock ----------------------------------------------------------
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def time_up(self) -> bool:
        if self.max_evals is not None:
            return self.evaluations >= self.max_evals
        if self.stop_value is not None and self.best_val <= self.stop_value + 1e-9:
            return True
        return self.elapsed() >= self.time_limit

    # ---- evaluation (the only door to the objective) ---------------------
    def evaluate(self, chrom: Chromosome) -> float:
        sol, val, st = evaluate_chromosome(chrom, self.prob)
        self.last_solution = sol
        self.evaluations += 1
        self.evals_by_component[self.component] = \
            self.evals_by_component.get(self.component, 0) + 1
        self.overlap += st.overlap_repairs
        self.endurance += st.endurance_repairs
        if st.total == 0:
            self.clean += 1
        if val < self.best_val - 1e-12:
            self.best_val, self.best_sol = val, sol
            self.convergence.append((self.elapsed(), val))
        return val

    def result(self, algorithm: str, **extra) -> RunResult:
        if self.best_sol is None:
            raise RuntimeError("no solution evaluated")
        # independent final verification of the returned solution
        evaluate_checked(self.best_sol, self.prob.inst, self.prob.setting, self.prob.E)
        for k, v in self.evals_by_component.items():
            extra[f"evals_{k}"] = v
        return RunResult(algorithm, self.best_sol, self.best_val, self.elapsed(),
                         self.evaluations, self.iterations, self.clean, self.overlap,
                         self.endurance, list(self.convergence), True, extra)


# ----------------------------------------------------------------------
# random generators
# ----------------------------------------------------------------------

def random_span(rng: random.Random, max_span: int) -> int:
    """Span in 1..max_span, short sorties more likely (weight 1/s) but all reachable."""
    weights = [1.0 / s for s in range(1, max_span + 1)]
    return rng.choices(range(1, max_span + 1), weights=weights)[0]


def random_drone_value(rng: random.Random, prob: Problem, exclude: Optional[int] = None) -> int:
    """A non-zero assignment value: a span, or a loop value (-1 / -2) when allowed."""
    for _ in range(20):
        if prob.allow_loops and rng.random() < 0.25:
            v = rng.choice((-1, -2))
        else:
            v = random_span(rng, prob.max_span)
        if v != exclude:
            return v
    return v


def random_assign(prob: Problem, rng: random.Random) -> List[int]:
    assign = [0] * (prob.n + 2)
    density = rng.uniform(0.0, 0.5)
    for c in prob.eligible_list:
        if rng.random() < density:
            assign[c] = random_drone_value(rng, prob)
    return assign


# ----------------------------------------------------------------------
# genetic operators
# ----------------------------------------------------------------------

def order_crossover(p1: List[int], p2: List[int], rng: random.Random) -> List[int]:
    n = len(p1)
    if n < 2:
        return list(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(child[a:b + 1])
    fill = iter(x for x in p2 if x not in used)
    for i in range(n):
        if child[i] is None:
            child[i] = next(fill)
    return child


def mutate_perm(perm: List[int], rng: random.Random) -> None:
    n = len(perm)
    if n < 2:
        return
    op = rng.choice(("swap", "inversion", "insertion"))
    i, j = sorted(rng.sample(range(n), 2))
    if op == "swap":
        perm[i], perm[j] = perm[j], perm[i]
    elif op == "inversion":
        perm[i:j + 1] = reversed(perm[i:j + 1])
    else:
        perm.insert(j, perm.pop(i))


def mutate_assign(assign: List[int], prob: Problem, rate: float, rng: random.Random) -> None:
    for c in prob.eligible_list:
        if rng.random() < rate:
            if assign[c] == 0:
                assign[c] = random_drone_value(rng, prob)
            elif rng.random() < 0.5:
                assign[c] = 0
            else:
                assign[c] = random_drone_value(rng, prob, exclude=assign[c])


def tournament(pop: List[Chromosome], k: int, rng: random.Random) -> Chromosome:
    return min(rng.sample(pop, min(k, len(pop))), key=lambda c: c.fitness)


# ----------------------------------------------------------------------
# Nearest Neighbor construction (initial solution and baseline)
# ----------------------------------------------------------------------

def nn_order(prob: Problem) -> List[int]:
    """Truck-only Nearest Neighbor visiting order (ties broken by node id)."""
    T = prob.T
    left, order, cur = set(prob.customers), [], 0
    while left:
        nxt = min(left, key=lambda v: (T[cur, v], v))
        order.append(nxt)
        left.remove(nxt)
        cur = nxt
    return order


def nearest_neighbor(prob: Problem, ctx: Optional[RunContext] = None) -> Chromosome:
    """NN tour, then greedily turn customers into drone customers (span 1, or a loop when
    allowed) while the makespan improves. Deterministic."""
    own = ctx is None
    if own:
        ctx = RunContext(prob, 0, 1e9)
    cur = Chromosome(nn_order(prob), [0] * (prob.n + 2))
    best = ctx.evaluate(cur)
    options = [1] + ([-1, -2] if prob.allow_loops else [])
    improved = True
    while improved:
        improved = False
        cand_best, cand = best, None
        for c in prob.eligible_list:
            if cur.assign[c] != 0:
                continue
            for v in options:
                t = cur.copy()
                t.assign[c] = v
                val = ctx.evaluate(t)
                if val < cand_best - 1e-12:
                    cand_best, cand = val, t.copy()
        if cand is not None:
            # keep the repaired assignment written back by the decoder
            cur, best, improved = cand, cand_best, True
    cur.fitness = best
    return cur
