"""Adaptive Large Neighborhood Search (ALNS) for the TSP-D under the DMN rules.

Solution: the chromosome (perm, assign) of dmn_encoding.py, so every candidate is decoded
(feasible by construction, repairs counted) and verified by the shared evaluator.

ITERATION  destroy (remove q customers) -> repair (re-insert them) -> accept / reject.
  q is drawn in [1, max(2, 40% of n)].

DESTROY operators (customers are removed from both the truck route and the drone sorties)
  random     q random customers: diversification.
  worst      customers whose presence costs the most: for a truck customer the detour
             saving of removing it, for a drone customer its flight length (roulette with
             exponent 3 so the worst are likely but not certain). Targets the long detours
             and the wasteful sorties of the current solution.
  related    Shaw removal: a random customer and those closest to it (truck time). Frees a
             geographical area so truck route AND sorties there can be rebuilt together.
  drone      customers currently served by the drone (up to q): lets the repair re-decide
             which customers deserve a sortie and with which launch / rendezvous.
  segment    a contiguous block of the visiting order: rebuilds a part of the route.

REPAIR operators (each removed customer is inserted at a position of the visiting order AND
given an assignment: truck, normal sortie with span s, or loop). Customers not yet re-inserted
are kept as truck placeholders at the end so that every candidate is a complete solution.
  greedy     best truck position, then the best drone assignment tried at the two best
             positions (spans 1,2,3,4,5,to-the-end, and loops when allowed).
  regret2    inserts first the customer that would lose the most if not inserted now
             (difference between its best and second-best position), then as greedy.
  noisy      like greedy but the position is drawn among the 3 best (random-weighted), and
             one random drone option is tried: diversification.

ADAPTATION  Ropke-Pisinger scoring: sigma1 = 33 (new global best), sigma2 = 9 (improves the
current solution), sigma3 = 3 (accepted worse). Weights are updated every `segment_len`
iterations with reaction factor `reaction`; destroy and repair operators are drawn by roulette.
ACCEPTANCE  simulated annealing; T0 so that a solution 5% worse than the start is accepted
with probability 0.5; geometric cooling driven by the elapsed fraction of the time budget.
"""
import math
from typing import List, Tuple

from .dmn_common import RunContext, RunResult, nearest_neighbor
from .dmn_encoding import Chromosome, Problem

DESTROY = ["random", "worst", "related", "drone", "segment"]
REPAIR = ["greedy", "regret2", "noisy"]


class ALNSState:
    def __init__(self, ctx: RunContext, start: Chromosome = None, segment_len: int = 50,
                 reaction: float = 0.2, sigmas=(33, 9, 3), start_accept: float = 0.05,
                 final_ratio: float = 0.001):
        self.ctx, self.prob = ctx, ctx.prob
        prob = self.prob
        self.cur = (start if start is not None else nearest_neighbor(prob, ctx)).copy()
        if self.cur.fitness == float("inf"):
            ctx.evaluate(self.cur)
        self.cur_sol = ctx.last_solution
        self.best = self.cur.copy()
        self.segment_len, self.reaction, self.sigmas = segment_len, reaction, sigmas
        self.w_d, self.w_r = [1.0] * len(DESTROY), [1.0] * len(REPAIR)
        self.s_d, self.s_r = [0.0] * len(DESTROY), [0.0] * len(REPAIR)
        self.u_d, self.u_r = [0] * len(DESTROY), [0] * len(REPAIR)
        self.T0 = max(1e-9, -start_accept * self.cur.fitness / math.log(0.5))
        self.final_ratio = final_ratio
        self.iteration = 0
        self.q_max = max(2, int(0.4 * prob.n))
        self.options = sorted({1, 2, 3, 4, 5, prob.max_span} & set(range(1, prob.max_span + 1)))
        if prob.allow_loops:
            self.options += [-1, -2]
        self.usage = {"destroy": dict.fromkeys(DESTROY, 0), "repair": dict.fromkeys(REPAIR, 0)}

    # ---- helpers ---------------------------------------------------------
    def _roulette(self, weights: List[float]) -> int:
        r = self.ctx.rng.random() * sum(weights)
        acc = 0.0
        for i, w in enumerate(weights):
            acc += w
            if r <= acc:
                return i
        return len(weights) - 1

    def _temperature(self) -> float:
        frac = min(1.0, self.ctx.elapsed() / self.ctx.time_limit)
        return self.T0 * (self.final_ratio ** frac)

    # ---- destroy ---------------------------------------------------------
    def _contributions(self) -> List[Tuple[float, int]]:
        T, D = self.prob.T, self.prob.D
        sol = self.cur_sol
        route = sol.route
        out = []
        for i in range(1, len(route) - 1):
            a, c, b = route[i - 1], route[i], route[i + 1]
            out.append((T[a, c] + T[c, b] - T[a, b], c))
        for a, c, b in sol.sorties:
            out.append((D[a, c] + D[c, b], c))
        return out

    def destroy(self, kind: str, q: int) -> List[int]:
        rng, prob, cur = self.ctx.rng, self.prob, self.cur
        custs = list(prob.customers)
        if kind == "random":
            return rng.sample(custs, q)
        if kind == "worst":
            ranked = sorted(self._contributions(), reverse=True)
            removed = []
            while len(removed) < q and ranked:
                idx = int(len(ranked) * (rng.random() ** 3))
                removed.append(ranked.pop(idx)[1])
            return removed
        if kind == "related":
            seed = rng.choice(custs)
            T = prob.T
            rel = sorted((T[seed, c] + T[c, seed], c) for c in custs if c != seed)
            removed = [seed]
            while len(removed) < q and rel:
                idx = int(len(rel) * (rng.random() ** 2))
                removed.append(rel.pop(idx)[1])
            return removed
        if kind == "drone":
            drone = [c for c in custs if cur.assign[c] != 0]
            rng.shuffle(drone)
            removed = drone[:q]
            rest = [c for c in custs if c not in removed]
            while len(removed) < q:
                removed.append(rest.pop(rng.randrange(len(rest))))
            return removed
        start = rng.randrange(0, len(cur.perm) - q + 1)             # segment
        return cur.perm[start:start + q]

    # ---- repair ------------------------------------------------------------
    def _cand(self, perm, assign, pending, c, pos, a) -> Chromosome:
        p = perm[:pos] + [c] + perm[pos:] + pending
        asg = list(assign)
        asg[c] = a
        ch = Chromosome(p, asg)
        self.ctx.evaluate(ch)
        return ch

    def _positions(self, perm, assign, pending, c):
        res = []
        for pos in range(len(perm) + 1):
            ch = self._cand(perm, assign, pending, c, pos, 0)
            res.append((ch.fitness, pos))
        res.sort()
        return res

    def repair(self, kind: str, partial: Chromosome, removed: List[int]) -> Chromosome:
        ctx, prob, rng = self.ctx, self.prob, self.ctx.rng
        perm, assign = list(partial.perm), list(partial.assign)
        pending = list(removed)
        rng.shuffle(pending)
        while pending:
            if kind == "regret2":
                best_c, best_regret, best_list = None, -1.0, None
                for c in pending:
                    others = [x for x in pending if x != c]
                    lst = self._positions(perm, assign, others, c)
                    regret = (lst[1][0] - lst[0][0]) if len(lst) > 1 else 0.0
                    if regret > best_regret:
                        best_c, best_regret, best_list = c, regret, lst
                c, lst = best_c, best_list
                pending.remove(c)
            else:
                c = pending.pop(0)
                lst = self._positions(perm, assign, pending, c)
            if kind == "noisy":
                k = min(len(lst) - 1, int((rng.random() ** 2) * 3))
                best_val, best_pos = lst[k]
            else:
                best_val, best_pos = lst[0]
            best_a = 0
            if c in prob.eligible:
                if kind == "noisy":
                    tries = [(best_pos, rng.choice(self.options))]
                else:
                    tries = [(pos, a) for _, pos in lst[:2] for a in self.options]
                for pos, a in tries:
                    ch = self._cand(perm, assign, pending, c, pos, a)
                    if ch.fitness < best_val - 1e-12:
                        best_val, best_pos, best_a = ch.fitness, pos, ch.assign[c]
            perm.insert(best_pos, c)
            assign[c] = best_a
        final = Chromosome(perm, assign)
        ctx.evaluate(final)
        return final

    # ---- one iteration -------------------------------------------------------
    def step(self) -> None:
        ctx, rng = self.ctx, self.ctx.rng
        self.iteration += 1
        ctx.iterations += 1
        d, r = self._roulette(self.w_d), self._roulette(self.w_r)
        self.u_d[d] += 1
        self.u_r[r] += 1
        self.usage["destroy"][DESTROY[d]] += 1
        self.usage["repair"][REPAIR[r]] += 1
        q = rng.randint(1, self.q_max)
        removed = self.destroy(DESTROY[d], q)
        rem = set(removed)
        partial = Chromosome([c for c in self.cur.perm if c not in rem],
                             [0 if c in rem else a for c, a in enumerate(self.cur.assign)])
        cand = self.repair(REPAIR[r], partial, removed)
        sol = ctx.last_solution
        new_best = cand.fitness < self.best.fitness - 1e-12
        better = cand.fitness < self.cur.fitness - 1e-12
        T = self._temperature()
        accept = better or rng.random() < math.exp(-(cand.fitness - self.cur.fitness) / max(T, 1e-12))
        score = 0.0
        if new_best:
            self.best = cand.copy()
            score = self.sigmas[0]
        elif better:
            score = self.sigmas[1]
        elif accept:
            score = self.sigmas[2]
        if accept:
            self.cur, self.cur_sol = cand, sol
        self.s_d[d] += score
        self.s_r[r] += score
        if self.iteration % self.segment_len == 0:
            for w, s, u in ((self.w_d, self.s_d, self.u_d), (self.w_r, self.s_r, self.u_r)):
                for i in range(len(w)):
                    if u[i] > 0:
                        w[i] = (1 - self.reaction) * w[i] + self.reaction * s[i] / u[i]
                    w[i] = max(w[i], 0.05)
                    s[i], u[i] = 0.0, 0


def run_alns(prob: Problem, seed: int, time_limit: float, stop_value=None,
             max_evals=None, **kw) -> RunResult:
    ctx = RunContext(prob, seed, time_limit, stop_value, max_evals)
    alns = ALNSState(ctx, **kw)
    while not ctx.time_up():
        alns.step()
    extra = {f"destroy_{k}": v for k, v in alns.usage["destroy"].items()}
    extra.update({f"repair_{k}": v for k, v in alns.usage["repair"].items()})
    return ctx.result("ALNS", **extra)
