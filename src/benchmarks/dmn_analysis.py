"""Aggregation, optimality gaps, comparison tables and statistical tests.

Reads <results-dir>/DMN_B1/dmn_runs.csv and DMN_B2/dmn_runs.csv and writes
  <results-dir>/DMN_B1|DMN_B2/
      dmn_aggregated.csv       best / mean / worst / std makespan, runtime, iterations,
                               evaluations, feasibility, sorties, gaps per
                               (instance, endurance, setting, budget, algorithm)
      dmn_gaps.csv             per algorithm x (endurance, setting, budget): average / best /
                               worst gap, % of instances (best run) and % of runs at the optimum
      comparison_table.csv/.md average gap of every algorithm for every endurance / setting
      comparison_by_family.csv average gap per instance family
      hybrid_budget_split.csv  measured GA / TS time share and effort of the 50/50 hybrid
  <results-dir>/DMN_comparison/
      dmn_all_gaps.csv, comparison_all_algorithms.csv/.md, dmn_statistics.csv, budget_study.csv

GAP DEFINITION  gap(%) = 100 (my makespan - published value) / published value. The published
values are the optimal values proven by the benchmark authors, so the gap is an OPTIMALITY GAP
(the optimality itself is the authors' claim). A negative gap would mean either a better
solution than the published optimum or a rules mismatch: it is reported loudly.
STATISTICS  paired per-instance means of the gap: Wilcoxon signed-rank for every pair of
algorithms (Holm-corrected within each endurance/setting group), Friedman test over all
algorithms and Nemenyi critical difference of the average ranks.
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OPT_TOL = 1e-6
KEYS = ["benchmark", "endurance", "pset", "time_budget"]


def load_runs(results_dir) -> pd.DataFrame:
    frames = []
    for b in ("B1", "B2"):
        path = Path(results_dir) / f"DMN_{b}" / "dmn_runs.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"no dmn_runs.csv found under {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    ok = df["error"].isna() & (df["final_feasible"] == 1)
    if (~ok).any():
        print(f"WARNING: {int((~ok).sum())} runs failed or are infeasible and are EXCLUDED from the "
              f"statistics (they are listed in the runs files).")
    below = df[(df["below_reference"] == 1)]
    if len(below):
        print(f"WARNING: {len(below)} runs found a makespan BELOW the published optimum. Either the "
              f"solution is better than the published one or the rules differ: check them!")
    return df[ok].copy()


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["benchmark", "family", "instance", "endurance", "pset", "time_budget", "algorithm"])
    agg = g.agg(
        n_runs=("makespan", "size"), optimum=("optimum", "first"),
        best_makespan=("makespan", "min"), mean_makespan=("makespan", "mean"),
        worst_makespan=("makespan", "max"), std_makespan=("makespan", "std"),
        mean_runtime=("runtime", "mean"), mean_time_to_best=("time_to_best", "mean"),
        mean_iterations=("iterations", "mean"), mean_evaluations=("evaluations", "mean"),
        feasibility_rate=("feasibility_rate", "mean"), n_feasible_final=("final_feasible", "sum"),
        mean_sorties=("n_sorties", "mean"), mean_loops=("n_loops", "mean"),
        best_gap=("gap_pct", "min"), mean_gap=("gap_pct", "mean"), worst_gap=("gap_pct", "max"),
        pct_runs_at_optimum=("reached_optimum", lambda s: 100.0 * s.mean()),
    ).reset_index()
    agg["std_makespan"] = agg["std_makespan"].fillna(0.0)
    agg["reached_optimum_best"] = (agg["best_gap"] <= OPT_TOL).astype(int)
    return agg


def gap_summary(agg: pd.DataFrame) -> pd.DataFrame:
    g = agg.groupby(KEYS + ["algorithm"])
    out = g.agg(
        n_instances=("instance", "nunique"), avg_gap=("mean_gap", "mean"),
        best_gap=("best_gap", "min"), worst_gap=("worst_gap", "max"),
        avg_best_run_gap=("best_gap", "mean"),
        pct_instances_at_optimum=("reached_optimum_best", lambda s: 100.0 * s.mean()),
        pct_runs_at_optimum=("pct_runs_at_optimum", "mean"),
        avg_runtime=("mean_runtime", "mean"), avg_time_to_best=("mean_time_to_best", "mean"),
        avg_evaluations=("mean_evaluations", "mean"), avg_feasibility_rate=("feasibility_rate", "mean"),
        avg_sorties=("mean_sorties", "mean"),
    ).reset_index()
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaN-safe)."""
    p = np.array(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    idx = [i for i in range(len(p)) if not math.isnan(p[i])]
    order = sorted(idx, key=lambda i: p[i])
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    from scipy.stats import studentized_range
    q = studentized_range.ppf(1 - alpha, k, np.inf)
    return float(q / math.sqrt(2) * math.sqrt(k * (k + 1) / (6.0 * n)))


def statistics(agg: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import friedmanchisquare, wilcoxon
    rows = []
    for key, grp in agg.groupby(KEYS):
        wide = grp.pivot(index="instance", columns="algorithm", values="mean_gap").dropna()
        algos = list(wide.columns)
        n = len(wide)
        meta = dict(zip(KEYS, key))
        if n < 6 or len(algos) < 2:
            rows.append({**meta, "test": "skipped", "group": "", "note": f"{n} instances / {len(algos)} algorithms"})
            continue
        pairs, ps, recs = list(itertools.combinations(algos, 2)), [], []
        for a, b in pairs:
            d = wide[a] - wide[b]
            if np.allclose(d, 0.0):
                p, stat = float("nan"), float("nan")
            else:
                stat, p = wilcoxon(wide[a], wide[b])
            ps.append(p)
            recs.append(dict(**meta, test="wilcoxon", group=f"{a} vs {b}", statistic=stat,
                             n_instances=n, a_better=int((d < -1e-12).sum()),
                             b_better=int((d > 1e-12).sum()), ties=int((d.abs() <= 1e-12).sum()),
                             median_gap_diff=float(d.median()), p_value=p))
        for r, ph in zip(recs, holm(ps)):
            r["p_holm"] = ph
            r["note"] = "paired Wilcoxon on per-instance mean gap, Holm-corrected within this group"
        rows.extend(recs)
        if len(algos) >= 3:
            cols = [wide[a].values for a in algos]
            try:
                stat, p = friedmanchisquare(*cols)
            except ValueError:
                stat, p = float("nan"), float("nan")
            ranks = wide.rank(axis=1, method="average").mean()
            cd = nemenyi_cd(len(algos), n)
            rows.append(dict(**meta, test="friedman", group="all", statistic=stat, n_instances=n,
                             p_value=p, note="average ranks: " + ", ".join(f"{a}={ranks[a]:.2f}" for a in algos)
                             + f" | Nemenyi CD(0.05)={cd:.2f}: ranks differing by more than CD are significantly different"))
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    def fmt(v):
        return floatfmt.format(v) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def comparison_table(gaps: pd.DataFrame) -> pd.DataFrame:
    t = gaps.pivot_table(index=["endurance", "pset", "time_budget"], columns="algorithm",
                         values="avg_gap").reset_index()
    t.columns.name = None
    return t


def hybrid_split(df: pd.DataFrame) -> pd.DataFrame:
    h = df[df["algorithm"] == "HYBRID"]
    if h.empty:
        return pd.DataFrame()
    return h.groupby(["benchmark", "endurance", "pset", "time_budget"]).agg(
        runs=("seed", "size"), ga_share_mean=("ga_share_actual", "mean"),
        ga_share_min=("ga_share_actual", "min"), ga_share_max=("ga_share_actual", "max"),
        ga_time_mean=("ga_time", "mean"), ts_time_mean=("ts_time", "mean"),
        evals_ga_mean=("evals_ga", "mean"), evals_ts_mean=("evals_ts", "mean"),
        ga_generations_mean=("ga_generations", "mean"), ts_iterations_mean=("ts_iterations", "mean"),
        max_step_ms_ga=("max_step_ms_ga", "max"), max_step_ms_ts=("max_step_ms_ts", "max"),
    ).reset_index()


def run_analysis(results_dir="results") -> dict:
    results_dir = Path(results_dir)
    df = load_runs(results_dir)
    agg = aggregate(df)
    gaps = gap_summary(agg)
    stats = statistics(agg)
    comp_dir = results_dir / "DMN_comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for b in sorted(agg["benchmark"].unique()):
        d = results_dir / f"DMN_{b}"
        d.mkdir(parents=True, exist_ok=True)
        a_b, g_b = agg[agg["benchmark"] == b], gaps[gaps["benchmark"] == b]
        a_b.round(6).to_csv(d / "dmn_aggregated.csv", index=False)
        g_b.round(6).to_csv(d / "dmn_gaps.csv", index=False)
        ct = comparison_table(g_b)
        ct.round(4).to_csv(d / "comparison_table.csv", index=False)
        (d / "comparison_table.md").write_text(
            f"# DMN-{b}: average optimality gap (%) per algorithm\n\n" + to_markdown(ct, "{:.3f}") + "\n",
            encoding="utf-8")
        fam = a_b.groupby(["family", "endurance", "pset", "time_budget", "algorithm"])["mean_gap"].mean().reset_index()
        fam.round(4).to_csv(d / "comparison_by_family.csv", index=False)
        hs = hybrid_split(df[df["benchmark"] == b])
        if len(hs):
            hs.round(4).to_csv(d / "hybrid_budget_split.csv", index=False)
    gaps.round(6).to_csv(comp_dir / "dmn_all_gaps.csv", index=False)
    allc = gaps.pivot_table(index=["benchmark", "endurance", "pset", "time_budget"],
                            columns="algorithm", values="avg_gap").reset_index()
    allc.columns.name = None
    allc.round(4).to_csv(comp_dir / "comparison_all_algorithms.csv", index=False)
    (comp_dir / "comparison_all_algorithms.md").write_text(
        "# All algorithms: average optimality gap (%)\n\n" + to_markdown(allc) + "\n", encoding="utf-8")
    stats.round(6).to_csv(comp_dir / "dmn_statistics.csv", index=False)
    if agg["time_budget"].nunique() > 1:
        bs = gaps.groupby(["benchmark", "time_budget", "algorithm"]).agg(
            avg_gap=("avg_gap", "mean"), pct_instances_at_optimum=("pct_instances_at_optimum", "mean")).reset_index()
        bs.round(4).to_csv(comp_dir / "budget_study.csv", index=False)
    return dict(runs=df, aggregated=agg, gaps=gaps, statistics=stats, comparison=allc)


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyse the DMN experiments.")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args(argv)
    out = run_analysis(args.results_dir)
    pd.set_option("display.width", 200)
    print("\nAverage optimality gap (%) per algorithm (lower is better):")
    print(out["comparison"].round(3).to_string(index=False))
    st = out["statistics"]
    fr = st[st["test"] == "friedman"]
    if len(fr):
        print("\nFriedman tests:")
        print(fr[KEYS + ["p_value", "note"]].round(4).to_string(index=False))
    print(f"\nFiles written under {args.results_dir} (DMN_B1, DMN_B2, DMN_comparison)")


if __name__ == "__main__":
    main()
