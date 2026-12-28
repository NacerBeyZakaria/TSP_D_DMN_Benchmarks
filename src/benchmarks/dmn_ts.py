"""Tabu Search (adapted from the project's earlier TS to the DMN rules).

Same search space as the GA. Moves: swap two customers in perm, insertion of a customer at
another position, and drone assign / remove / change span (or loop). Each iteration evaluates
a random SAMPLE of `neighborhood_size` moves, takes the best non-tabu one (or a tabu one that
beats the best-so-far: aspiration; if everything is tabu the best tabu neighbour is taken and
counted). Attribute-based tabu list with random tenure. TSState is steppable so the hybrid
can run it in time slices."""
import math
from typing import Dict, Optional, Tuple

from .dmn_common import RunContext, RunResult, nearest_neighbor, random_drone_value
from .dmn_encoding import Chromosome, Problem


class TSState:
    def __init__(self, ctx: RunContext, start: Chromosome, neighborhood_size: int = 50,
                 tenure_min: Optional[int] = None, tenure_max: Optional[int] = None):
        self.ctx, self.prob = ctx, ctx.prob
        self.neighborhood_size = neighborhood_size
        n = self.prob.n
        self.tenure_min = tenure_min if tenure_min is not None else max(3, int(math.sqrt(n)))
        self.tenure_max = tenure_max if tenure_max is not None else self.tenure_min + 4
        self.current = start.copy()
        if self.current.fitness == float("inf"):
            ctx.evaluate(self.current)
        self.best = self.current.copy()
        self.tabu: Dict[Tuple, int] = {}
        self.iteration = 0
        self.stats = {"aspiration": 0, "forced": 0, "identical": 0, "blocked": 0}

    # ---- moves -------------------------------------------------------
    def _sample_move(self):
        rng, prob, cur = self.ctx.rng, self.prob, self.current
        n = len(cur.perm)
        r = rng.random()
        if prob.eligible_list and r < 0.4:
            c = rng.choice(prob.eligible_list)
            if cur.assign[c] == 0:
                new = random_drone_value(rng, prob)
            elif rng.random() < 0.5:
                new = 0
            else:
                new = random_drone_value(rng, prob, exclude=cur.assign[c])
            return ("assign", c, new)
        i, j = rng.sample(range(n), 2)
        return ("swap", i, j) if r < 0.7 else ("insert", i, j)

    def _key(self, move):
        kind, a, b = move
        perm = self.current.perm
        if kind == "swap":
            x, y = perm[a], perm[b]
            return ("swap", min(x, y), max(x, y))
        if kind == "insert":
            return ("move", perm[a])
        return ("assign", a)

    def _apply(self, move) -> Chromosome:
        kind, a, b = move
        new = Chromosome(list(self.current.perm), list(self.current.assign))
        if kind == "swap":
            new.perm[a], new.perm[b] = new.perm[b], new.perm[a]
        elif kind == "insert":
            new.perm.insert(b, new.perm.pop(a))
        else:
            new.assign[a] = b
        return new

    # ---- one iteration -------------------------------------------------
    def step(self) -> None:
        ctx = self.ctx
        self.iteration += 1
        ctx.iterations += 1
        sig = self.current.signature()
        cands = []
        for _ in range(self.neighborhood_size):
            move = self._sample_move()
            key = self._key(move)
            nb = self._apply(move)
            ctx.evaluate(nb)
            if nb.signature() == sig:
                self.stats["identical"] += 1
            else:
                cands.append((nb.fitness, key, nb, self.tabu.get(key, 0) > self.iteration))
            if ctx.time_up():
                break
        if not cands:
            return
        cands.sort(key=lambda t: t[0])
        chosen = None
        for fit, key, nb, is_tabu in cands:
            if not is_tabu:
                chosen = (key, nb)
                break
            if fit < self.best.fitness - 1e-12:
                chosen = (key, nb)
                self.stats["aspiration"] += 1
                break
            self.stats["blocked"] += 1
        if chosen is None:
            chosen = (cands[0][1], cands[0][2])
            self.stats["forced"] += 1
        key, nb = chosen
        self.current = nb
        self.tabu[key] = self.iteration + ctx.rng.randint(self.tenure_min, self.tenure_max)
        if nb.fitness < self.best.fitness - 1e-12:
            self.best = nb.copy()


def run_ts(prob: Problem, seed: int, time_limit: float, stop_value=None,
           max_evals=None, **kw) -> RunResult:
    ctx = RunContext(prob, seed, time_limit, stop_value, max_evals)
    ts = TSState(ctx, nearest_neighbor(prob, ctx), **kw)
    while not ctx.time_up():
        ts.step()
    return ctx.result("TS", **{f"ts_{k}": v for k, v in ts.stats.items()})
