"""Experiment runner: algorithms x instances x settings x endurances x seeds -> CSV.

FAIR-COMPARISON RULES (enforced here)
  * every algorithm solves the same (instance, endurance, setting) with the SAME rules, the
    same shared evaluator and the same wall-clock budget (or the same evaluation budget with
    --max-evaluations, which makes runs exactly reproducible);
  * stochastic algorithms (GA, TS, HYBRID, ALNS) use the same list of seeds 0..seeds-1;
    deterministic ones (NN, LKH) run once;
  * the returned solution of every run is re-verified (structure + endurance) and compared with
    the published optimum; a run that fails is recorded with its error, never dropped;
  * a combination without published reference (Pset9 at E=40) is skipped and reported.
Output: <results-dir>/DMN_B1/dmn_runs.csv and <results-dir>/DMN_B2/dmn_runs.csv (one row per run,
written as soon as the run ends -> interruptible and resumable with --resume).
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .dmn_algorithms import ALGORITHMS, DEFAULT_ALGORITHMS, is_stochastic, run_algorithm
from .dmn_encoding import Problem
from .dmn_reader import BENCHMARKS, DEFAULT_DATA_DIR, load_benchmark
from .dmn_settings import ALL_PSETS, LOOP_FREE_PSETS, get_setting

FIELDS = [
    "benchmark", "instance", "family", "n_customers", "endurance", "pset", "algorithm",
    "seed", "time_budget", "max_evaluations", "makespan", "optimum", "gap_pct",
    "reached_optimum", "below_reference", "runtime", "time_to_best", "iterations",
    "evaluations", "clean_decodes", "feasibility_rate", "overlap_repairs",
    "endurance_repairs", "final_feasible", "n_sorties", "n_loops",
    "ga_time", "ts_time", "ga_share_actual", "evals_ga", "evals_ts", "ga_generations",
    "ts_iterations", "max_step_ms_ga", "max_step_ms_ts", "tour_source", "convergence",
    "error",
]
KEY_FIELDS = ("benchmark", "instance", "endurance", "pset", "algorithm", "seed", "time_budget")
OPT_TOL = 1e-6


def _compress(conv, max_points=60):
    if len(conv) > max_points:
        step = len(conv) / max_points
        conv = [conv[int(i * step)] for i in range(max_points - 1)] + [conv[-1]]
    return ";".join(f"{t:.4f}:{v:.4f}" for t, v in conv)


def gap_percent(value: float, optimum: float) -> float:
    """100 * (value - optimum) / optimum, with float / rounding noise (|gap| < 1e-6 %) clamped to 0."""
    g = 100.0 * (value - optimum) / optimum
    return 0.0 if abs(g) < 1e-6 else g


def run_task(task):
    """Execute one run (top-level function: usable with multiprocessing on Windows)."""
    (bench, inst_name, E, pset, alg, seed, tl, data_dir, opts) = task
    row = dict.fromkeys(FIELDS, "")
    row.update(benchmark=bench, instance=inst_name, endurance=E, pset=pset, algorithm=alg,
               seed=seed, time_budget=tl, max_evaluations=opts.get("max_evals") or "",
               final_feasible=0)
    try:
        bm = load_benchmark(bench, data_dir)
        inst = bm.instances[inst_name]
        ref = bm.reference(E, inst_name, pset)
        row.update(family=inst.family, n_customers=inst.n, optimum=ref.optimum)
        prob = Problem(inst, get_setting(pset), E)
        extra_opts = {}
        if alg == "LKH" and opts.get("lkh_path"):
            extra_opts["lkh_path"] = opts["lkh_path"]
        res = run_algorithm(alg, prob, seed, tl,
                            stop_value=ref.optimum if opts.get("stop_at_optimum") else None,
                            max_evals=opts.get("max_evals"), **extra_opts)
        g = gap_percent(res.best_makespan, ref.optimum)
        e = res.extra
        row.update(
            makespan=round(res.best_makespan, 8), gap_pct=round(g, 8),
            reached_optimum=int(g <= OPT_TOL), below_reference=int(g < -OPT_TOL),
            runtime=round(res.runtime, 5),
            time_to_best=round(res.convergence[-1][0], 5) if res.convergence else 0.0,
            iterations=res.iterations, evaluations=res.evaluations,
            clean_decodes=res.clean_decodes, feasibility_rate=round(res.feasibility_rate, 5),
            overlap_repairs=res.overlap_repairs, endurance_repairs=res.endurance_repairs,
            final_feasible=int(res.final_feasible),
            n_sorties=len(res.best_solution.normal_sorties),
            n_loops=len(res.best_solution.loops),
            ga_time=round(e.get("ga_time", 0.0), 5) if "ga_time" in e else "",
            ts_time=round(e.get("ts_time", 0.0), 5) if "ts_time" in e else "",
            ga_share_actual=round(e["ga_share_actual"], 5) if "ga_share_actual" in e else "",
            evals_ga=e.get("evals_ga", ""), evals_ts=e.get("evals_ts", ""),
            ga_generations=e.get("ga_generations", ""), ts_iterations=e.get("ts_iterations", ""),
            max_step_ms_ga=round(e["max_step_ms_ga"], 3) if "max_step_ms_ga" in e else "",
            max_step_ms_ts=round(e["max_step_ms_ts"], 3) if "max_step_ms_ts" in e else "",
            tour_source=("lkh" if e.get("tour_source") == 1 else "held-karp") if alg == "LKH" else "",
            convergence=_compress(res.convergence))
    except Exception as exc:                          # recorded, never hidden
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _key(row):
    return (row["benchmark"], row["instance"], str(row["endurance"]), str(row["pset"]),
            row["algorithm"], str(row["seed"]), f"{float(row['time_budget']):.6g}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DMN-B1 / DMN-B2 experiments (GA, TS, HYBRID 50/50, ALNS, LKH).")
    p.add_argument("--benchmark", choices=["B1", "B2", "both"], default="both")
    p.add_argument("--endurance", choices=["20", "40", "both"], default="20")
    p.add_argument("--psets", type=int, nargs="+", default=LOOP_FREE_PSETS,
                   help="problem settings 1..9 (default 1 2 3 4, the loop-free ones)")
    p.add_argument("--algorithms", nargs="+", default=DEFAULT_ALGORITHMS, choices=sorted(ALGORITHMS))
    p.add_argument("--seeds", type=int, default=10, help="independent runs of each stochastic algorithm")
    p.add_argument("--time-limit", type=float, nargs="+", default=[1.0],
                   help="wall-clock budget per run in seconds (several values = budget study)")
    p.add_argument("--max-evaluations", type=int, default=None,
                   help="evaluation budget instead of time: exactly reproducible runs")
    p.add_argument("--instances", nargs="+", help="explicit instance names")
    p.add_argument("--sample", type=int, default=None,
                   help="use N evenly spaced instances per benchmark (pilot studies)")
    p.add_argument("--stop-at-optimum", action="store_true",
                   help="stop a run once the published optimum is reached (runtime then = time to optimum)")
    p.add_argument("--lkh-path", default=None, help="LKH executable (otherwise exact Held-Karp tours are used)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def build_tasks(args):
    benches = BENCHMARKS if args.benchmark == "both" else (args.benchmark,)
    ends = (20, 40) if args.endurance == "both" else (int(args.endurance),)
    tasks, skipped = [], 0
    for b in benches:
        bm = load_benchmark(b, args.data_dir)
        names = args.instances if args.instances else bm.names()
        names = [n for n in names if n in bm.instances]
        if args.sample and args.sample < len(names):
            step = len(names) / args.sample
            names = [names[int(i * step)] for i in range(args.sample)]
        for E in ends:
            for pset in args.psets:
                get_setting(pset)
                for name in names:
                    if bm.reference(E, name, pset) is None:
                        skipped += 1
                        continue
                    for tl in args.time_limit:
                        for alg in args.algorithms:
                            seeds = range(args.seeds) if is_stochastic(alg) else [0]
                            for s in seeds:
                                tasks.append((b, name, E, pset, alg, s, tl, args.data_dir,
                                              {"lkh_path": args.lkh_path,
                                               "stop_at_optimum": args.stop_at_optimum,
                                               "max_evals": args.max_evaluations}))
    return tasks, skipped


def main(argv=None):
    args = parse_args(argv)
    tasks, skipped = build_tasks(args)
    results_dir = Path(args.results_dir)
    outs = {}
    done = set()
    for b in BENCHMARKS:
        path = results_dir / f"DMN_{b}" / "dmn_runs.csv"
        outs[b] = path
        if path.exists():
            if args.resume:
                with open(path, newline="", encoding="utf-8") as f:
                    done.update(_key(r) for r in csv.DictReader(f))
            elif not args.overwrite and any(t[0] == b for t in tasks):
                sys.exit(f"{path} already exists. Use --resume to continue or --overwrite to replace.")
    todo = [t for t in tasks if _key({"benchmark": t[0], "instance": t[1], "endurance": t[2],
                                      "pset": t[3], "algorithm": t[4], "seed": t[5],
                                      "time_budget": t[6]}) not in done]
    est = sum(t[6] for t in todo if is_stochastic(t[4])) / max(1, args.workers)
    cores = os.cpu_count() or 1
    print(f"runs to execute: {len(todo)} (already done: {len(tasks) - len(todo)}; "
          f"combinations without reference skipped: {skipped})")
    print(f"estimated wall-clock time: {est / 60:.1f} min with {args.workers} worker(s) on {cores} cores")
    if args.workers > max(1, cores // 2):
        print("WARNING: many parallel workers share the CPU, so time-limited algorithms get less "
              "computation per run. For the final timing use --workers 1 (or at most half the cores).")

    handles, writers = {}, {}

    def open_out(b):
        if b not in handles:
            outs[b].parent.mkdir(parents=True, exist_ok=True)
            fresh = not (args.resume and outs[b].exists())
            handles[b] = open(outs[b], "w" if fresh else "a", newline="", encoding="utf-8")
            writers[b] = csv.DictWriter(handles[b], fieldnames=FIELDS)
            if fresh:
                writers[b].writeheader()
        return writers[b], handles[b]

    t0, n_done, n_err = time.time(), 0, 0

    def record(row):
        nonlocal n_done, n_err
        w, h = open_out(row["benchmark"])
        w.writerow(row)
        h.flush()
        n_done += 1
        if row["error"] or not row["final_feasible"]:
            n_err += 1
            print(f"  FAILED {row['benchmark']} {row['instance']} P{row['pset']} {row['algorithm']} "
                  f"seed {row['seed']}: {row['error']}", flush=True)
        if n_done % 50 == 0 or n_done == len(todo):
            print(f"  [{n_done}/{len(todo)}] {time.time() - t0:.0f}s elapsed, {n_err} failed", flush=True)

    if args.workers <= 1:
        for t in todo:
            record(run_task(t))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed([pool.submit(run_task, t) for t in todo]):
                record(fut.result())
    for h in handles.values():
        h.close()
    print(f"finished: {n_done} runs, {n_err} failed. Results in {results_dir}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
