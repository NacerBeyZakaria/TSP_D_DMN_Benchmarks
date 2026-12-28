"""Exact TSP-D solver (OR-Tools CP-SAT) under the rules of the nine DMN settings.

PURPOSE  Solve small DMN instances to proven optimality and compare with (a) the published
optimal values and (b) the metaheuristics. If this independent model reproduces the published
optimum, both the model and the published value are confirmed; a different value would reveal
a rules mismatch. Every solution returned is rebuilt, verified by dmn_feasibility and
re-evaluated by the shared evaluator (dmn_evaluator): the reported makespan is the evaluator's.

WHY CP-SAT AND NOT SCIP  the same problem can be written as a MILP for SCIP / Gurobi, but
PySCIPOpt could not be loaded on the Windows machine of this project (application-control block of
its DLL), while OR-Tools runs there. CP-SAT also handles the "if the truck goes i -> j then ..."
timing constraints natively (no big-M) and proved 10-customer instances optimal in seconds.

MODEL (nodes: 0 start depot, 1..n customers, n+1 end depot)
  x[i,j]    truck arc (AddCircuit); y[c]  customer c is skipped by the truck (served by the drone)
  s[a,c,b]  normal sortie: launch at a, customer c, recovery at b. Only triples whose flight +
            sigma_R <= E exist (necessary in every battery setting)
  lp[h,c]   loop (settings 5-9): the drone serves c and comes back to the node h that hosts it
            (a customer visited by the truck, or the end depot); several loops per node are allowed
  pos       order along the truck route (a launch precedes its recovery)
  f         "drone is away when the truck leaves this node": launch / recovery alternate, so there is
            one drone and no overlapping sorties; no loop while the drone is away
  arr, rdy, lpt, dep, dar   truck arrival, ready after recovery, ready after loops, departure
            after launch, drone arrival; at a node the order is recovery -> loops -> launch.
  Endurance: flight + sigma_R <= E (filter); no landing (settings 2,4,6,8): rdy[b] - dep[a] <= E
            (waiting counts); setting 9: none.
  Objective: minimise lpt[end depot]. Two redundant (valid) inequalities make the lower bound
            strong: makespan >= truck driving + launches + recoveries + waiting + loops, and
            makespan >= total busy time of the single drone (sorties never overlap).
NUMERICS  times are scaled by 10**7 (integers for CP-SAT), rounding error below 2e-6 minutes.

Run:  python run_dmn.py exact --benchmark B1 --endurance 20 --psets 3 4 --sample 6 --time-limit 60
"""
import argparse
import csv
import sys
import time
from pathlib import Path

from ortools.sat.python import cp_model

from .dmn_common import RunContext, nearest_neighbor
from .dmn_encoding import Problem
from .dmn_evaluator import makespan
from .dmn_feasibility import check_solution
from .dmn_reader import BENCHMARKS, DEFAULT_DATA_DIR, load_benchmark
from .dmn_settings import ALL_PSETS, get_setting
from .dmn_solution import DMNSolution, format_solution

SCALE = 10 ** 7
EPS = 1e-9


def solve_exact(inst, setting, E, time_limit=60.0, cp_workers=4, use_hint=True, log=False):
    """Solve one (instance, setting, endurance). Returns a dict with the status, bound, the
    evaluator-verified makespan and the solution."""
    n, END = inst.n, inst.end
    T, D = inst.tauT, inst.tauD
    elig = sorted(inst.eligible)
    sL, sR = setting.sigma_L, setting.sigma_R
    sRs = int(round(sR * SCALE))

    def tt(i, j):
        return int(round(float(T[i, j]) * SCALE))

    def launch_cost(i):                      # launch time charged when leaving node i
        return int(round(sL * SCALE)) if (i != 0 or setting.launch_depot) else 0

    def flight(a, c, b):
        return float(D[a, c] + D[c, b])

    def loop_flight(h, c):
        return float((D[0, c] if h == END else D[h, c]) + D[c, h])

    def battery_ok(fl):
        return (not setting.battery) or (fl + sR <= E + EPS)

    # ---- warm start / horizon: the Nearest Neighbor solution of the same run rules ----------
    prob = Problem(inst, setting, E)
    ctx = RunContext(prob, 0, 1e9)
    nearest_neighbor(prob, ctx)
    hint_sol, ub = ctx.best_sol, ctx.best_val
    H = int(ub * SCALE) + 10 ** 5

    m = cp_model.CpModel()
    # ---- truck circuit -------------------------------------------------------------------------
    x = {(i, j): m.NewBoolVar(f"x{i}_{j}") for i in range(0, n + 1)
         for j in range(1, END + 1) if i != j}
    y = {c: m.NewBoolVar(f"y{c}") for c in range(1, n + 1)}
    true_lit = m.NewBoolVar("true")
    m.Add(true_lit == 1)
    m.AddCircuit([(i, j, v) for (i, j), v in x.items()] + [(c, c, y[c]) for c in y]
                 + [(END, 0, true_lit)])
    pos = [m.NewIntVar(0, n + 1, f"pos{i}") for i in range(n + 2)]
    m.Add(pos[0] == 0)
    for (i, j), v in x.items():
        m.Add(pos[j] == pos[i] + 1).OnlyEnforceIf(v)

    # ---- sorties and loops -------------------------------------------------------------------
    s = {}
    for c in elig:
        for a in [0] + list(range(1, n + 1)):
            if a == c:
                continue
            for b in list(range(1, n + 1)) + [END]:
                if b == c or b == a:
                    continue
                if battery_ok(flight(a, c, b)):
                    s[a, c, b] = m.NewBoolVar(f"s{a}_{c}_{b}")
    lp = {}
    if setting.loops:
        for c in elig:
            for h in list(range(1, n + 1)) + [END]:
                if h != c and battery_ok(loop_flight(h, c)):
                    lp[h, c] = m.NewBoolVar(f"l{h}_{c}")
    for c in range(1, n + 1):
        mine = [v for (a, cc, b), v in s.items() if cc == c] + [v for (h, cc), v in lp.items() if cc == c]
        m.Add(sum(mine) == y[c])             # skipped by the truck <=> served by exactly one drone move
    Lb = [m.NewBoolVar(f"L{i}") for i in range(n + 2)]
    Rb = [m.NewBoolVar(f"R{i}") for i in range(n + 2)]
    HasLoop = [m.NewBoolVar(f"H{i}") for i in range(n + 2)]
    for i in range(n + 2):
        m.Add(sum(v for (a, c, b), v in s.items() if a == i) == Lb[i])
        m.Add(sum(v for (a, c, b), v in s.items() if b == i) == Rb[i])
        loops_here = [v for (h, c), v in lp.items() if h == i]
        for v in loops_here:
            m.AddImplication(v, HasLoop[i])
        m.Add(sum(loops_here) >= HasLoop[i]) if loops_here else m.Add(HasLoop[i] == 0)
        if 1 <= i <= n:
            m.AddImplication(Lb[i], y[i].Not())
            m.AddImplication(Rb[i], y[i].Not())
            for v in loops_here:
                m.AddImplication(v, y[i].Not())      # the host must be visited by the truck
    for (a, c, b), v in s.items():
        m.Add(pos[b] >= pos[a] + 1).OnlyEnforceIf(v)

    # ---- one drone: alternation launch / recovery, no loop while the drone is away -----------
    f = [m.NewBoolVar(f"f{i}") for i in range(n + 2)]
    m.Add(f[0] == Lb[0])
    m.Add(f[END] == 0)
    for (i, j), v in x.items():
        m.Add(f[i] == 1).OnlyEnforceIf([v, Rb[j]])
        m.Add(f[j] == Lb[j]).OnlyEnforceIf([v, Rb[j]])
        m.Add(f[i] == 0).OnlyEnforceIf([v, Rb[j].Not(), Lb[j]])
        m.Add(f[j] == 1).OnlyEnforceIf([v, Rb[j].Not(), Lb[j]])
        m.Add(f[j] == f[i]).OnlyEnforceIf([v, Rb[j].Not(), Lb[j].Not()])
        m.Add(f[i] == 0).OnlyEnforceIf([v, Rb[j].Not(), HasLoop[j]])

    # ---- timing ------------------------------------------------------------------------------------
    arr = [m.NewIntVar(0, H, f"arr{i}") for i in range(n + 2)]
    rdy = [m.NewIntVar(0, H, f"rdy{i}") for i in range(n + 2)]
    lpt = [m.NewIntVar(0, H, f"lpt{i}") for i in range(n + 2)]
    dep = [m.NewIntVar(0, H, f"dep{i}") for i in range(n + 2)]
    dar = [m.NewIntVar(0, H, f"dar{i}") for i in range(n + 2)]
    m.Add(arr[0] == 0)
    m.Add(rdy[0] == 0)
    m.Add(lpt[0] == 0)
    m.Add(dep[0] >= launch_cost(0) * Lb[0])
    for j in range(1, n + 2):
        m.Add(rdy[j] >= arr[j])
        m.Add(rdy[j] >= arr[j] + sRs).OnlyEnforceIf(Rb[j])
        m.Add(rdy[j] >= dar[j] + sRs).OnlyEnforceIf(Rb[j])
        loop_cost = sum(int(round((sL + loop_flight(j, c) + sR) * SCALE)) * v
                        for (h, c), v in lp.items() if h == j)
        m.Add(lpt[j] >= rdy[j] + loop_cost)
        m.Add(dep[j] >= lpt[j] + launch_cost(j) * Lb[j])
    for (i, j), v in x.items():
        m.Add(arr[j] >= dep[i] + tt(i, j)).OnlyEnforceIf(v)
    for (a, c, b), v in s.items():
        m.Add(dar[b] >= dep[a] + int(round(flight(a, c, b) * SCALE))).OnlyEnforceIf(v)
        if setting.battery and not setting.landing:          # hovering: waiting uses the battery
            m.Add(rdy[b] - dep[a] <= int(round(E * SCALE))).OnlyEnforceIf(v)

    # ---- redundant valid inequality: strong lower bound ---------------------------------------
    wait = {b: m.NewIntVar(0, H, f"w{b}") for b in range(1, END + 1)}
    for b in wait:
        m.Add(wait[b] >= dar[b] - arr[b]).OnlyEnforceIf(Rb[b])
    loops_total = sum(int(round((sL + loop_flight(h, c) + sR) * SCALE)) * v for (h, c), v in lp.items())
    m.Add(lpt[END] >= sum(tt(i, j) * v for (i, j), v in x.items())
          + sum(launch_cost(i) * Lb[i] for i in range(n + 1)) + sRs * sum(Rb)
          + sum(wait.values()) + loops_total)
    # drone-capacity inequality: sorties and loops never overlap in time, so the makespan is at
    # least the total time the drone is busy (launch + flight + recovery of every sortie / loop)
    drone_busy = sum((launch_cost(a) + int(round(flight(a, c, b) * SCALE)) + sRs) * v
                     for (a, c, b), v in s.items()) + loops_total
    m.Add(lpt[END] >= drone_busy)
    m.Minimize(lpt[END])

    # ---- warm start (a feasible solution of the same rules; it does not restrict the search) -----
    if use_hint and hint_sol is not None:
        used = set()
        nodes = list(hint_sol.route)
        for u in range(len(nodes) - 1):
            used.add((nodes[u], nodes[u + 1]))
        hs = {t for t in hint_sol.normal_sorties}
        hl = {(h, c) for h, c, _ in hint_sol.loops}
        drone = set(hint_sol.drone_customers())
        for (i, j), v in x.items():
            m.AddHint(v, 1 if (i, j) in used else 0)
        for c, v in y.items():
            m.AddHint(v, 1 if c in drone else 0)
        for key, v in s.items():
            m.AddHint(v, 1 if key in hs else 0)
        for key, v in lp.items():
            m.AddHint(v, 1 if key in hl else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(cp_workers)
    solver.parameters.linearization_level = 2
    solver.parameters.log_search_progress = bool(log)
    t0 = time.perf_counter()
    status = solver.Solve(m)
    runtime = time.perf_counter() - t0

    out = dict(status=solver.StatusName(status), runtime=runtime, n_sortie_vars=len(s),
               n_loop_vars=len(lp), objective=None, bound=None, makespan=None, solution=None,
               verified=False, message="", nn_value=ub)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return out
    out["objective"] = solver.ObjectiveValue() / SCALE
    out["bound"] = solver.BestObjectiveBound() / SCALE
    nxt = {i: j for (i, j), v in x.items() if solver.BooleanValue(v)}
    route, cur = [0], 0
    while cur != END:
        cur = nxt[cur]
        route.append(cur)
    sorties = [k for k, v in s.items() if solver.BooleanValue(v)]
    sorties += [(h, c, h) for (h, c), v in lp.items() if solver.BooleanValue(v)]
    sol = DMNSolution(route, sorties)
    ok, msg = check_solution(sol, inst, setting, E)
    out["verified"], out["message"] = ok, msg
    if ok:
        out["makespan"] = makespan(sol, inst, setting)
        out["solution"] = sol
    return out


# ----------------------------------------------------------------------
# command line: run, compare with the published optimum and with the metaheuristics
# ----------------------------------------------------------------------
FIELDS = ["benchmark", "instance", "endurance", "pset", "status", "proved_optimal", "exact_makespan",
          "best_bound", "published_optimum", "diff_to_published", "matches_published",
          "runtime", "verified", "n_sortie_vars", "n_loop_vars", "nn_value", "solution"]


def _load_metaheuristics(results_dir, budget):
    import pandas as pd
    frames = []
    for b in BENCHMARKS:
        p = Path(results_dir) / f"DMN_{b}" / "dmn_aggregated.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        return None
    agg = pd.concat(frames, ignore_index=True)
    if budget is None:
        budget = agg.time_budget.max()
    return agg[agg.time_budget == budget], budget


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Exact CP-SAT solver on DMN instances.")
    p.add_argument("--benchmark", choices=["B1", "B2", "both"], default="both")
    p.add_argument("--endurance", choices=["20", "40", "both"], default="20")
    p.add_argument("--psets", type=int, nargs="+", default=[3, 4])
    p.add_argument("--instances", nargs="+")
    p.add_argument("--sample", type=int, default=6, help="N evenly spaced instances per benchmark")
    p.add_argument("--time-limit", type=float, default=60.0, help="seconds per solve")
    p.add_argument("--cp-workers", type=int, default=4, help="CP-SAT threads per solve")
    p.add_argument("--no-hint", action="store_true", help="do not warm-start from the NN solution")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--results-dir", default="results")
    p.add_argument("--compare-results", default=None,
                   help="results folder of the metaheuristic experiments (e.g. results_pilot_large)")
    p.add_argument("--compare-budget", type=float, default=None,
                   help="time budget of the metaheuristic runs to compare with (default: the largest)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--log", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.results_dir) / "DMN_exact"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "dmn_exact_runs.csv"
    done = set()
    if runs_path.exists():
        if args.resume:
            with open(runs_path, newline="", encoding="utf-8") as fh:
                done = {(r["benchmark"], r["instance"], r["endurance"], r["pset"]) for r in csv.DictReader(fh)}
        elif not args.overwrite:
            sys.exit(f"{runs_path} exists: use --resume to continue or --overwrite to replace it.")
    benches = BENCHMARKS if args.benchmark == "both" else (args.benchmark,)
    ends = (20, 40) if args.endurance == "both" else (int(args.endurance),)
    cases = []
    for b in benches:
        bm = load_benchmark(b, args.data_dir)
        names = [n for n in (args.instances or bm.names()) if n in bm.instances]
        if args.sample and not args.instances and args.sample < len(names):
            step = len(names) / args.sample
            names = [names[int(i * step)] for i in range(args.sample)]
        for E in ends:
            for p in args.psets:
                for nm in names:
                    if bm.reference(E, nm, p) is not None:
                        cases.append((b, nm, E, p))
    todo = [c for c in cases if (c[0], c[1], str(c[2]), str(c[3])) not in done]
    print(f"{len(todo)} exact solves to run ({len(cases) - len(todo)} already done), "
          f"time limit {args.time_limit:g} s each, {args.cp_workers} CP-SAT threads")
    mode = "a" if (args.resume and runs_path.exists()) else "w"
    with open(runs_path, mode, newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if mode == "w":
            w.writeheader()
        for k, (b, nm, E, p) in enumerate(todo, 1):
            bm = load_benchmark(b, args.data_dir)
            ref = bm.reference(E, nm, p)
            row = dict.fromkeys(FIELDS, "")
            row.update(benchmark=b, instance=nm, endurance=E, pset=p, published_optimum=ref.optimum)
            try:
                r = solve_exact(bm.instances[nm], get_setting(p), E, args.time_limit,
                                args.cp_workers, not args.no_hint, args.log)
                diff = None if r["makespan"] is None else r["makespan"] - ref.optimum
                row.update(status=r["status"], proved_optimal=int(r["status"] == "OPTIMAL"),
                           exact_makespan="" if r["makespan"] is None else round(r["makespan"], 7),
                           best_bound="" if r["bound"] is None else round(r["bound"], 7),
                           diff_to_published="" if diff is None else round(diff, 7),
                           matches_published="" if diff is None else int(abs(diff) < 1e-4),
                           runtime=round(r["runtime"], 3), verified=int(r["verified"]),
                           n_sortie_vars=r["n_sortie_vars"], n_loop_vars=r["n_loop_vars"],
                           nn_value=round(r["nn_value"], 7),
                           solution=format_solution(r["solution"]) if r["solution"] else r["message"])
            except Exception as exc:                                   # recorded, never hidden
                row["status"] = f"ERROR {type(exc).__name__}: {exc}"
            w.writerow(row)
            fh.flush()
            print(f"  [{k}/{len(todo)}] {b} {nm[-8:]} E{E} P{p}: {row['status']} "
                  f"exact={row['exact_makespan']} published={ref.optimum:.6f} "
                  f"match={row['matches_published']} {row['runtime']}s", flush=True)
    _summarise(runs_path, out_dir, args)
    return 0


def _gap(value, optimum):
    """gap in % with float noise (< 1e-6 %) clamped to 0 (avoids printing '-0.000')."""
    g = 100.0 * (value - optimum) / optimum
    return g.where(g.abs() >= 1e-6, 0.0)


def _summarise(runs_path, out_dir, args):
    import pandas as pd
    df = pd.read_csv(runs_path)
    ok = df[df.exact_makespan.notna()].copy()
    lines = ["# Exact CP-SAT solver on DMN instances", ""]
    lines.append(f"Solves: {len(df)} | solved to proven optimality: {int(df.proved_optimal.fillna(0).sum())} | "
                 f"found a solution: {len(ok)} | solution verified by the evaluator: {int(ok.verified.sum())}")
    if len(ok):
        proven = ok[ok.proved_optimal == 1]
        lines.append(f"Proven optimal AND equal to the published optimum (|diff| < 1e-4): "
                     f"{int(proven.matches_published.sum())} of {len(proven)}")
        lines.append(f"Mean solver runtime: {ok.runtime.mean():.1f} s (max {ok.runtime.max():.1f} s)")
        bad = proven[proven.matches_published == 0]
        if len(bad):
            lines += ["", "**ATTENTION: proven optima that differ from the published value** "
                      "(rules mismatch or error somewhere):", bad[["benchmark", "instance", "endurance", "pset",
                                                                   "exact_makespan", "published_optimum"]].to_string(index=False)]
    cmp_df = ok.copy()
    if args.compare_results:
        loaded = _load_metaheuristics(args.compare_results, args.compare_budget)
        if loaded is not None:
            agg, budget = loaded
            key = ["benchmark", "instance", "endurance", "pset"]
            for alg in sorted(agg.algorithm.unique()):
                a = agg[agg.algorithm == alg][key + ["best_makespan", "mean_makespan"]].rename(
                    columns={"best_makespan": f"{alg}_best", "mean_makespan": f"{alg}_mean"})
                cmp_df = cmp_df.merge(a, on=key, how="left")
            lines += ["", f"Metaheuristics: runs of {args.compare_results} with a {budget:g} s budget "
                      f"(columns <ALG>_best / <ALG>_mean = best / mean makespan over seeds)."]
            algs = sorted(agg.algorithm.unique())
            gaps = []
            for alg in algs:
                col = f"{alg}_mean"
                if col in cmp_df and cmp_df[col].notna().any():
                    sub = cmp_df[cmp_df[col].notna()]
                    gaps.append((alg, len(sub), _gap(sub[col], sub.published_optimum).mean(),
                                 _gap(sub[f"{alg}_best"], sub.published_optimum).mean()))
            if gaps:
                lines += ["", "| algorithm | instances compared | mean gap of the mean run (%) | mean gap of the best run (%) |",
                          "|---|---|---|---|"] + [f"| {a} | {n} | {g1:.3f} | {g2:.3f} |" for a, n, g1, g2 in gaps]
                eg = _gap(ok.exact_makespan, ok.published_optimum).mean()
                lines.append("| CP-SAT (exact, time-limited) | %d | %.3f | %.3f |" % (len(ok), eg, eg))
    cmp_df.to_csv(out_dir / "dmn_exact_comparison.csv", index=False)
    (out_dir / "dmn_exact_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nFiles: {runs_path}, {out_dir / 'dmn_exact_comparison.csv'}, {out_dir / 'dmn_exact_summary.md'}")


if __name__ == "__main__":
    sys.exit(main())