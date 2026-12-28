"""Genetic Algorithm (adapted from the project's earlier GA to the DMN rules).

Chromosome (perm, assign) of dmn_encoding.py; fitness = makespan from the shared
evaluator; tournament selection; Order Crossover on perm + uniform crossover on assign;
swap / inversion / insertion mutation + drone-gene mutation; elitism; counted repairs.
Initial population: the Nearest Neighbor solution, ~25% NN-ordered tours with random drone
genes, the rest random permutations with random drone genes.
GAState is steppable (one generation per step) so the hybrid can time-slice it."""
from typing import List

from .dmn_common import (RunContext, RunResult, nearest_neighbor, nn_order, mutate_assign,
                         mutate_perm, order_crossover, random_assign, tournament)
from .dmn_encoding import Chromosome, Problem


class GAState:
    def __init__(self, ctx: RunContext, pop_size: int = 60, crossover_rate: float = 0.9,
                 mutation_rate: float = 0.4, tournament_size: int = 3, n_elite: int = 2):
        self.ctx, self.prob = ctx, ctx.prob
        self.pop_size, self.crossover_rate = pop_size, crossover_rate
        self.mutation_rate, self.tournament_size, self.n_elite = mutation_rate, tournament_size, n_elite
        self.assign_rate = min(0.3, 1.5 / max(1, len(self.prob.eligible_list)))
        self.population: List[Chromosome] = []
        self.generations = 0

    def initialize(self) -> None:
        ctx, prob, rng = self.ctx, self.prob, self.ctx.rng
        pop = [nearest_neighbor(prob, ctx)]
        order = nn_order(prob)
        n_nn_like = self.pop_size // 4
        while len(pop) < self.pop_size and not ctx.time_up():
            perm = list(order) if n_nn_like > 0 else rng.sample(prob.customers, len(prob.customers))
            n_nn_like -= 1
            ch = Chromosome(perm, random_assign(prob, rng))
            ctx.evaluate(ch)
            pop.append(ch)
        self.population = sorted(pop, key=lambda c: c.fitness)

    def step(self) -> None:
        """One generation (stops early if the time budget ends)."""
        ctx, prob, rng = self.ctx, self.prob, self.ctx.rng
        pop = self.population
        offspring = [c.copy() for c in pop[:self.n_elite]]
        while len(offspring) < self.pop_size:
            p1 = tournament(pop, self.tournament_size, rng)
            p2 = tournament(pop, self.tournament_size, rng)
            if rng.random() < self.crossover_rate:
                perm = order_crossover(p1.perm, p2.perm, rng)
                assign = [a if rng.random() < 0.5 else b for a, b in zip(p1.assign, p2.assign)]
            else:
                perm, assign = list(p1.perm), list(p1.assign)
            if rng.random() < self.mutation_rate:
                mutate_perm(perm, rng)
            mutate_assign(assign, prob, self.assign_rate, rng)
            child = Chromosome(perm, assign)
            ctx.evaluate(child)
            offspring.append(child)
            if ctx.time_up():
                break
        merged = offspring if len(offspring) >= self.pop_size else offspring + pop
        self.population = sorted(merged, key=lambda c: c.fitness)[:self.pop_size]
        self.generations += 1
        ctx.iterations += 1


def run_ga(prob: Problem, seed: int, time_limit: float, stop_value=None,
           max_evals=None, **kw) -> RunResult:
    ctx = RunContext(prob, seed, time_limit, stop_value, max_evals)
    ga = GAState(ctx, **kw)
    ga.initialize()
    while not ctx.time_up():
        ga.step()
    return ctx.result("GA", generations=ga.generations)
