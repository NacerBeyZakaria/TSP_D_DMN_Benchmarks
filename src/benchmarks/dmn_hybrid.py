"""Hybrid GA + TS with a BALANCED 50% / 50% computational budget.

HOW THE 50/50 SPLIT IS IMPLEMENTED AND MEASURED
  * One total wall-clock budget T (identical to the stand-alone algorithms).
  * The hybrid is a TIME-SLICE scheduler. Two steppable components exist: the GA (one
    generation per step) and a Tabu Search job (one iteration per step). Each step lasts a
    few milliseconds. The scheduler keeps two clocks (perf_counter around every step) and
    always runs the component whose accumulated time, divided by its share, is smaller:
        run GA   if  t_GA / share_GA  <=  t_TS / share_TS     else run TS.
    With 50/50 the two clocks therefore never differ by more than one step, so neither
    component can consume more than its allocation plus one step (the longest step of each
    component is recorded in the result: max_step_ms_ga / max_step_ms_ts).
  * The initialisation of the GA population (and the NN start) is charged to the GA clock.
  * With an evaluation budget (max_evals, used for exact replication) the same rule balances
    the number of EVALUATIONS of each component instead of the time.
  * Measured and returned: ga_time, ts_time, actual ga_share, evaluations and iterations of
    each component (evals_ga / evals_ts, ga_generations / ts_iterations).

HOW THE TWO COMPONENTS COOPERATE (memetic scheme)
  * TS jobs refine the best individuals of the GA population that have NOT been refined
    before (`ts_iterations` iterations per job, started from a copy, so the GA keeps evolving
    while the job runs, one slice at a time).
  * When a job finishes, the improved chromosome is written back (Lamarckian) replacing the
    individual it started from if that one is still in the population, otherwise replacing
    the current worst individual (only if it is better than the worst).
  * If every individual was already refined, a fresh TS job starts from the current best.
"""
import time
from typing import Optional

from .dmn_common import RunContext, RunResult
from .dmn_encoding import Chromosome, Problem
from .dmn_ga import GAState
from .dmn_ts import TSState


def run_hybrid(prob: Problem, seed: int, time_limit: float, stop_value=None,
               max_evals=None, ga_share: float = 0.5, pop_size: int = 60, ts_iterations: int = 30,
               ts_neighborhood: int = 50) -> RunResult:
    if not 0.0 < ga_share < 1.0:
        raise ValueError("ga_share must be in (0, 1)")
    ts_share = 1.0 - ga_share
    ctx = RunContext(prob, seed, time_limit, stop_value, max_evals)
    clock = time.perf_counter
    spent = {"ga": 0.0, "ts": 0.0}
    max_step = {"ga": 0.0, "ts": 0.0}
    ts_jobs = 0

    work = {"ga": 0.0, "ts": 0.0}      # what the scheduler balances: time, or evaluations

    def charge(comp, t_start, e_start):
        d = clock() - t_start
        spent[comp] += d
        max_step[comp] = max(max_step[comp], d)
        work[comp] += (ctx.evaluations - e_start) if max_evals is not None else d

    ga = GAState(ctx, pop_size=pop_size)
    ctx.component = "ga"
    t, e0 = clock(), ctx.evaluations
    ga.initialize()
    charge("ga", t, e0)

    job: Optional[TSState] = None
    origin = None
    left = 0
    refined = set()

    while not ctx.time_up():
        if work["ga"] / ga_share <= work["ts"] / ts_share:
            ctx.component = "ga"
            t, e0 = clock(), ctx.evaluations
            ga.step()
            charge("ga", t, e0)
            continue

        ctx.component = "ts"
        t, e0 = clock(), ctx.evaluations
        if job is None:
            cand = next((c for c in ga.population if c.signature() not in refined), None)
            if cand is None:
                cand = ga.population[0]
            origin = cand.signature()
            refined.add(origin)
            job = TSState(ctx, cand.copy(), neighborhood_size=ts_neighborhood)
            left = ts_iterations
            ts_jobs += 1
        job.step()
        left -= 1
        if left <= 0:
            best = job.best
            idx = next((i for i, c in enumerate(ga.population) if c.signature() == origin), None)
            if idx is None:
                idx = len(ga.population) - 1                       # replace the worst
            if best.fitness < ga.population[idx].fitness - 1e-12:
                ga.population[idx] = best.copy()                    # Lamarckian write-back
                refined.add(best.signature())
                ga.population.sort(key=lambda c: c.fitness)
            job = None
        charge("ts", t, e0)

    total = spent["ga"] + spent["ts"]
    return ctx.result(
        "HYBRID",
        ga_time=spent["ga"], ts_time=spent["ts"],
        ga_share_actual=(spent["ga"] / total) if total > 0 else 0.0,
        ga_generations=ga.generations, ts_iterations=ctx.iterations - ga.generations,
        ts_jobs=ts_jobs,
        max_step_ms_ga=1000 * max_step["ga"], max_step_ms_ts=1000 * max_step["ts"])
