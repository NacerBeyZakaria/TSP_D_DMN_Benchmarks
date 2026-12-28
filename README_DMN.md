# TSP-D on the official DMN-B1 / DMN-B2 benchmarks

Self-contained module for the benchmarks of Dell'Amico, Montemanni and Novellani (2021),
*Benchmark Instances and Optimal Solutions for the Traveling Salesman Problem with Drone*.
It does **not** import or modify your earlier project files (`src/*.py`, `results/`):
it only adds `src/benchmarks/`, `tests/dmn/`, `data/dmn/`, `run_dmn.py` and, when you run
experiments, new folders under `results/`.

## 1. Contents

```
run_dmn.py                  single entry point (validate | test | pilot | experiment | analyze | plots)
requirements_dmn.txt        numpy, pandas, scipy, matplotlib
data/dmn/                   the four official archives (read directly from the zips)
src/benchmarks/
    dmn_settings.py         the 9 problem settings (Table 1 of the paper) as data
    dmn_reader.py           reads instances (tauT, tauD, Cprime) and the reference solutions
    dmn_solution.py         solution = truck route + sorties (+ loops); notation of the references
    dmn_evaluator.py        THE makespan evaluator (shared by every algorithm)
    dmn_feasibility.py      structure, eligibility, one drone, endurance (landing / hovering)
    dmn_encoding.py         chromosome (perm + assign), decoder with counted repairs
    dmn_common.py           run context (clock, counters, best, convergence), operators, Nearest Neighbor
    dmn_ga.py  dmn_ts.py  dmn_hybrid.py  dmn_alns.py  dmn_lkh.py  dmn_algorithms.py
    dmn_exact.py            exact CP-SAT model of the nine settings (needs ortools)
    dmn_experiment.py       runner (resume, workers, per-run CSV)
    dmn_analysis.py         aggregation, optimality gaps, tables, Wilcoxon / Friedman / Nemenyi
    dmn_plots.py            figures (300 dpi PNG)
    dmn_validate.py         recomputes the 2,312 published solutions
tests/dmn/                  unit tests (the exact-solver tests need ortools)
```

## 2. Installation (Windows PowerShell)

Copy the contents of the zip into your project folder (it only adds new files and folders), then:

```powershell
cd C:\Users\DELL\Documents\Python\RO\TSP_D
venv\Scripts\activate
pip install -r requirements_dmn.txt
python run_dmn.py validate        # must end with: VALIDATION PASSED  (2312 / 2312)
python run_dmn.py test            # 67 tests, 1 skipped (needs an LKH executable)
```

## 3. What the benchmark is (verified on the archives)

| | DMN-B1 | DMN-B2 |
|---|---|---|
| instances | 36 (10 customers, 12 nodes) | 100, P0..P99 (9 customers, 11 nodes) |
| drone-eligible customers | `Cprime.csv`: 8 or 9 of 10 | all |
| files per instance | `tauT.csv`, `tauD.csv`, `Cprime.csv` | `tauT.csv`, `tauD.csv` |

Node 0 is the start depot, node n+1 the end depot (the same place). Times are in minutes. The
endurance E (20 or 40) is the name of the solution file; launch and recovery times are 1 minute.
Each solution file gives, for every instance and each of the **nine problem settings**, the optimal
value and the solution `route (launch customer rendezvous) ...`; a sortie with launch = rendezvous
is a *loop*. 324 + 288 + 900 + 800 = **2,312 reference solutions** (no setting 9 at E = 40).

| setting | launch/recovery times | launch time at the start depot | loops | battery | drone may land to wait |
|---|---|---|---|---|---|
| 1 | 1 min | no | no | yes | yes |
| 2 | 1 min | no | no | yes | no (hovers) |
| 3 | 1 min | yes | no | yes | yes |
| 4 | 1 min | yes | no | yes | no (hovers) |
| 5 | 0 | - | yes | yes | yes |
| 6 | 0 | - | yes | yes | no |
| 7 | 1 min | no | yes | yes | yes |
| 8 | 1 min | yes | yes | yes | no |
| 9 | 0 | - | yes | no | - |

The paper's running text swaps the launch time at the depot of settings 7 and 8; the published
solutions follow Table 1 (above). This is checked by `tests/dmn/test_reference_solutions.py`.

## 4. The rules implemented (all validated against the 2,312 published solutions)

* One truck, one drone, one customer per sortie, elementary truck route 0 -> ... -> n+1.
* The truck may serve customers while the drone flies; whoever arrives first at the rendezvous waits.
* Launch takes sigma_L, recovery sigma_R. A node may recover a drone and launch another.
* Sorties cannot overlap in time (they may touch at a node).
* Loops (settings 5-9): the drone serves a customer and returns to the node it left; the truck waits.
  Loops at the depot are performed on arrival at the end depot; their outbound leg uses the
  start-depot row of `tauD` (the end-depot row of the files is zero).
* Endurance, landing allowed (1, 3, 5, 7): flight + sigma_R <= E. Hovering (2, 4, 6, 8): the time from
  the end of the launch to the end of the recovery, waiting included, <= E. Setting 9: none.
* Makespan = time the truck reaches the end depot.

Your earlier model (and your PDF model with C5 / C10) is **not** one of these nine settings: in particular
the earlier rule "flight + launch + recovery <= E" rejects 12-33% of the published optimal solutions.

## 5. Algorithms

All five approaches (plus the Nearest Neighbor baseline) evaluate through the same decoder, the same
feasibility checks and the same evaluator, and start from the same Nearest Neighbor solution.

* **GA** - chromosome (visiting order + drone gene per customer: 0 truck, s = normal sortie spanning s truck
  edges, -1 / -2 loop); OX + uniform crossover, swap / inversion / insertion mutation, elitism, tournament.
  The encoding can express every one of the 2,312 published solutions (tested).
* **TS** - same space; swap / insertion / drone assign-remove-change moves, sampled neighbourhood (50 moves),
  attribute tabu list with random tenure, aspiration.
* **HYBRID (50 % GA / 50 % TS)** - a time-slice scheduler. Two steppable components (one GA generation / one
  TS iteration per step, a few ms) and two clocks; at each step the component whose accumulated time divided by
  its share is smaller runs, so neither can exceed its allocation by more than one step. TS jobs refine the
  best not-yet-refined GA individuals and are written back (Lamarckian). The run file records `ga_time`,
  `ts_time`, `ga_share_actual`, `evals_ga`, `evals_ts`, `max_step_ms_*` and `hybrid_budget_split.csv`
  summarises them. With `--max-evaluations` the split is balanced in evaluations (exactly 50 / 50).
* **ALNS** - destroy: random, worst (detour / flight length), related (Shaw), drone customers, segment;
  repair: greedy two-stage, regret-2, noisy greedy; Ropke-Pisinger adaptive weights (33 / 9 / 3, segments of 50
  iterations); simulated-annealing acceptance with a time-driven cooling schedule. Every repair is a complete,
  decoded, verified solution.
* **LKH** (the "KHL" of the request) - route first, cluster second: a truck-only tour, then an exact dynamic
  programming split into truck and drone work (both orientations of the tour). The tour comes from the **LKH
  executable if you give `--lkh-path`**; otherwise it is the exact minimum-time tour (Held-Karp) and the result
  records `tour_source = held-karp`. The LKH wrapper could not be run in the development environment (no LKH
  binary there); the Held-Karp path and the DP are tested (the DP equals exhaustive enumeration). The method
  does not use loops (it returns loop-free solutions in every setting).

## 6. Experimental protocol

* Same instances, rules, evaluator and wall-clock budget for every algorithm; seeds 0..9 for the stochastic ones;
  deterministic ones (NN, LKH) run once; every returned solution is re-verified; failed runs are recorded.
* The paper reports no heuristic results or heuristic budgets (its solutions come from an exact solver), so the
  only valid comparison is with the **published optimal values**: gap(%) = 100 (mine - published) / published,
  an *optimality gap* (the optimality is the authors' claim). A negative gap is reported loudly: it would mean a
  better solution or a rules mismatch.
* **Choosing the time budget**: run the pilot, look at `results_pilot/DMN_comparison/budget_study.csv` and
  `plots/budget_study.png`, keep the smallest budget after which the average gap no longer improves noticeably,
  and write that choice (and the pilot) in the report before running the final experiment.
* Statistics: per-instance mean gap, Wilcoxon signed-rank for every pair (Holm-corrected within each
  endurance / setting group), Friedman test and Nemenyi critical difference.

## 7. Commands

```powershell
python run_dmn.py pilot                                   # budgets 0.25 / 0.5 / 1 s on a small sample
python run_dmn.py analyze --results-dir results_pilot
python run_dmn.py plots   --results-dir results_pilot

# each algorithm separately (here: B1, E = 20, settings 1-4, budget 1 s, 10 seeds)
python run_dmn.py experiment --benchmark B1 --algorithms GA     --time-limit 1 --seeds 10
python run_dmn.py experiment --benchmark B1 --algorithms TS     --time-limit 1 --seeds 10 --resume
python run_dmn.py experiment --benchmark B1 --algorithms HYBRID --time-limit 1 --seeds 10 --resume
python run_dmn.py experiment --benchmark B1 --algorithms ALNS   --time-limit 1 --seeds 10 --resume
python run_dmn.py experiment --benchmark B1 --algorithms LKH    --resume
python run_dmn.py experiment --benchmark B1 --algorithms LKH --lkh-path C:\tools\LKH.exe --resume

# full DMN-B1 and DMN-B2 experiments (all five algorithms, both endurances, loop-free settings)
python run_dmn.py experiment --benchmark B1 --endurance both --psets 1 2 3 4 --time-limit 1 --seeds 10 --resume
python run_dmn.py experiment --benchmark B2 --endurance both --psets 1 2 3 4 --time-limit 1 --seeds 10 --resume
# loop settings 5-9 (setting 9 has no reference at E = 40: skipped automatically)
python run_dmn.py experiment --benchmark both --endurance both --psets 5 6 7 8 9 --time-limit 1 --seeds 10 --resume

# tables, statistics and figures
python run_dmn.py analyze
python run_dmn.py plots
```
Cost: every stochastic run lasts its time budget. For 4 stochastic algorithms x 10 seeds, 136 instances and
4 settings at one endurance that is 21,760 runs, i.e. about 6 h at 1 s on one core. `--workers N` divides it, but
parallel runs share the CPU: for the timing of the final run use `--workers 1` or at most half of the cores.
`--resume` continues an interrupted run; `--overwrite` replaces existing files; `--max-evaluations N` replaces
the time budget by an evaluation budget and makes runs exactly reproducible; `--stop-at-optimum` stops a run
when the published optimum is reached (the runtime then is the time to the optimum).

## 8. Output files

```
results/DMN_B1/  and  results/DMN_B2/
    dmn_runs.csv              one row per run: makespan, published optimum, gap, runtime, time to best,
                              iterations, evaluations, feasibility rate, repairs, sorties, loops, hybrid
                              split, tour source, convergence curve, error
    dmn_aggregated.csv        best / mean / worst / std makespan, runtime, evaluations, feasibility, gaps per
                              (instance, endurance, setting, budget, algorithm)
    dmn_gaps.csv              average / best / worst gap, % of instances and of runs at the optimum
    comparison_table.csv/.md  average gap per algorithm for every endurance and setting
    comparison_by_family.csv  average gap per instance family
    hybrid_budget_split.csv   measured GA / TS share and effort of the hybrid
    plots/                    boxplots (gap, makespan per seed), convergence, gap by setting / family,
                              runtime, hybrid split
results/DMN_comparison/
    dmn_all_gaps.csv, comparison_all_algorithms.csv/.md, dmn_statistics.csv, budget_study.csv
    plots/                    gap_all_algorithms, performance_profile, budget_study
```

## 9. Limitations and honest notes

* The run files in this zip are **empty**: no experiment results are shipped. The numbers come from the runs you execute.
* The LKH executable wrapper is untested (see section 5); with Held-Karp the method is an exact-tour route-first heuristic.
* GA / TS / HYBRID / ALNS encode loops and long sorties; the LKH method does not use loops.
* Time-limited runs are not bit-for-bit reproducible across machines (the number of iterations depends on the speed);
  use `--max-evaluations` for exact replication.
* Optimality of the published values is the authors' claim; this module verifies their feasibility and values.

## 10. Exact solver (OR-Tools CP-SAT) on small instances

`src/benchmarks/dmn_exact.py` solves a DMN instance to proven optimality with the SAME rules as the
evaluator (all nine settings: loops, hovering endurance, launch time at the depot, sigma = 0 ...). It is
an independent model: if it reproduces the published optimum, the model AND the published value are
confirmed. Every solution it returns is rebuilt, verified by `dmn_feasibility` and re-evaluated by the
shared evaluator. CP-SAT is used instead of SCIP because PySCIPOpt cannot be loaded on this Windows
machine (application-control block of its DLL), while OR-Tools runs.

```powershell
pip install ortools
python run_dmn.py exact --benchmark B2 --endurance 20 --psets 3 4 --sample 6 --time-limit 60
python run_dmn.py exact --benchmark both --endurance both --psets 3 4 8 --sample 8 --time-limit 120 `
        --compare-results results_pilot_large --compare-budget 5 --resume
```
Options: `--instances P0 P1 ...` (explicit instances), `--cp-workers 8` (CP-SAT threads), `--no-hint` (do not
warm-start from the Nearest Neighbor solution), `--resume`, `--overwrite`.
Outputs in `results/DMN_exact/`: `dmn_exact_runs.csv` (status, makespan, bound, published optimum, difference,
runtime, verified, solution), `dmn_exact_comparison.csv` (the same plus the best / mean makespan of every
metaheuristic when `--compare-results` is given) and `dmn_exact_summary.md`.
Status OPTIMAL = proven optimal; FEASIBLE = best solution found when the time limit ended, together with the
lower bound reached (`best_bound`). Some instances (e.g. the B1 instance `20140810T123437v5`) need more than
60 s: raise `--time-limit` / `--cp-workers`; a FEASIBLE row is never reported as optimal.