"""Publication-quality figures (300 dpi PNG) for the DMN experiments.

Per benchmark  <results-dir>/DMN_B1/plots and DMN_B2/plots:
    gap_boxplot_E<E>.png          boxplots of the optimality gap of every run, one panel per setting
    makespan_boxplot_E<E>_P<p>.png makespan of every seed on six instances (published optimum dashed)
    convergence_E<E>.png          mean gap against time, one panel per setting
    gap_by_setting_E<E>.png       average gap per algorithm and setting
    gap_by_family_E<E>.png        average gap per instance family
    runtime_comparison.png        runtime and time needed to find the best solution
    hybrid_budget_split.png       measured GA / TS time share of the 50/50 hybrid
Across both benchmarks  <results-dir>/DMN_comparison/plots:
    gap_all_algorithms.png, performance_profile.png, budget_study.png (if several budgets)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dmn_analysis import aggregate, load_runs

ORDER = ["NN", "LKH", "GA", "TS", "HYBRID", "ALNS"]
COLORS = {"NN": "#9e9e9e", "LKH": "#8c564b", "GA": "#1f77b4", "TS": "#ff7f0e",
          "HYBRID": "#2ca02c", "ALNS": "#d62728"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100,
                     "savefig.dpi": 300, "axes.titlesize": 11, "axes.labelsize": 10})


def _algos(df):
    present = set(df["algorithm"])
    return [a for a in ORDER if a in present]


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _box(ax, data, algos, ylabel):
    arrs = [np.asarray(d, dtype=float) for d in data]
    bp = ax.boxplot(arrs, patch_artist=True, widths=0.6, showfliers=True,
                    flierprops=dict(markersize=2.5, alpha=0.5), medianprops=dict(color="black"))
    for patch, a in zip(bp["boxes"], algos):
        patch.set_facecolor(COLORS[a])
        patch.set_alpha(0.85)
    ax.set_xticks(range(1, len(algos) + 1))
    ax.set_xticklabels(algos, rotation=30, ha="right")
    ax.set_ylabel(ylabel)


def parse_conv(s):
    pts = []
    for tok in str(s).split(";"):
        if ":" in tok:
            t, v = tok.split(":")
            pts.append((float(t), float(v)))
    return pts


def plot_gap_boxplots(runs, bench, E, out):
    d = runs[(runs.benchmark == bench) & (runs.endurance == E)]
    psets = sorted(d.pset.unique())
    if not psets:
        return
    fig, axes = plt.subplots(1, len(psets), figsize=(3.6 * len(psets), 4.2), squeeze=False, sharey=True)
    for ax, p in zip(axes[0], psets):
        dp = d[d.pset == p]
        algos = _algos(dp)
        _box(ax, [dp[dp.algorithm == a].gap_pct for a in algos], algos, "optimality gap (%)" if p == psets[0] else "")
        ax.set_title(f"Setting {p}")
    fig.suptitle(f"DMN-{bench}, endurance {E}: gap of every run to the published optimum")
    _save(fig, out / f"gap_boxplot_E{E}.png")


def plot_makespan_boxplots(runs, bench, E, p, out, n_inst=6):
    d = runs[(runs.benchmark == bench) & (runs.endurance == E) & (runs.pset == p)]
    names = sorted(d.instance.unique())
    if not names:
        return
    step = max(1, len(names) // n_inst)
    names = names[::step][:n_inst]
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.4 * rows), squeeze=False)
    algos = [a for a in _algos(d) if a not in ("NN",)]
    for ax, name in zip(axes.ravel(), names):
        di = d[d.instance == name]
        _box(ax, [di[di.algorithm == a].makespan for a in algos], algos, "makespan (min)")
        ax.axhline(di.optimum.iloc[0], color="k", ls="--", lw=1, label="published optimum")
        ax.set_title(name if len(name) < 14 else name[-6:])
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"DMN-{bench}, endurance {E}, setting {p}: makespan of every seed")
    _save(fig, out / f"makespan_boxplot_E{E}_P{p}.png")


def plot_convergence(runs, bench, E, out, grid_pts=60):
    d = runs[(runs.benchmark == bench) & (runs.endurance == E)]
    if d.empty:
        return
    budget = d.time_budget.max()
    d = d[d.time_budget == budget]
    psets = sorted(d.pset.unique())
    grid = np.geomspace(max(1e-3, budget / 500.0), budget, grid_pts)   # log time axis
    fig, axes = plt.subplots(1, len(psets), figsize=(3.8 * len(psets), 4.0), squeeze=False, sharey=True)
    for ax, p in zip(axes[0], psets):
        dp = d[d.pset == p]
        for a in _algos(dp):
            curves = []
            for _, r in dp[dp.algorithm == a].iterrows():
                pts = parse_conv(r.convergence)
                if not pts:
                    continue
                ts, vs = np.array([x[0] for x in pts]), np.array([x[1] for x in pts])
                idx = np.searchsorted(ts, grid, side="right") - 1
                idx = np.clip(idx, 0, len(vs) - 1)
                curves.append(100.0 * (vs[idx] - r.optimum) / r.optimum)
            if curves:
                ax.plot(grid, np.mean(curves, axis=0), label=a, color=COLORS[a], lw=1.8)
        ax.set_title(f"Setting {p}")
        ax.set_xscale("log")
        ax.set_xlabel("time (s, log scale)")
        if p == psets[0]:
            ax.set_ylabel("mean gap to the optimum (%)")
    axes[0][-1].legend(fontsize=8)
    fig.suptitle(f"DMN-{bench}, endurance {E}: convergence (budget {budget:g} s)")
    _save(fig, out / f"convergence_E{E}.png")


def plot_gap_by_setting(agg, bench, E, out):
    d = agg[(agg.benchmark == bench) & (agg.endurance == E)]
    if d.empty:
        return
    d = d[d.time_budget == d.time_budget.max()]
    psets = sorted(d.pset.unique())
    algos = _algos(d)
    fig, ax = plt.subplots(figsize=(1.6 * len(psets) + 4, 4.0))
    w = 0.8 / len(algos)
    for i, a in enumerate(algos):
        vals = [d[(d.pset == p) & (d.algorithm == a)].mean_gap.mean() for p in psets]
        ax.bar(np.arange(len(psets)) + i * w, vals, w, label=a, color=COLORS[a])
    ax.set_xticks(np.arange(len(psets)) + w * (len(algos) - 1) / 2)
    ax.set_xticklabels([f"Setting {p}" for p in psets])
    ax.set_ylabel("average optimality gap (%)")
    ax.legend(ncol=3, fontsize=8)
    ax.set_title(f"DMN-{bench}, endurance {E}")
    _save(fig, out / f"gap_by_setting_E{E}.png")


def plot_gap_by_family(agg, bench, E, out):
    d = agg[(agg.benchmark == bench) & (agg.endurance == E)]
    if d.empty or d.family.nunique() < 2:
        return
    d = d[d.time_budget == d.time_budget.max()]
    fams, algos = sorted(d.family.unique()), _algos(d)
    fig, ax = plt.subplots(figsize=(1.8 * len(fams) + 4, 4.0))
    w = 0.8 / len(algos)
    for i, a in enumerate(algos):
        vals = [d[(d.family == f) & (d.algorithm == a)].mean_gap.mean() for f in fams]
        ax.bar(np.arange(len(fams)) + i * w, vals, w, label=a, color=COLORS[a])
    ax.set_xticks(np.arange(len(fams)) + w * (len(algos) - 1) / 2)
    ax.set_xticklabels(fams)
    ax.set_ylabel("average optimality gap (%)")
    ax.legend(ncol=3, fontsize=8)
    ax.set_title(f"DMN-{bench}, endurance {E}: by instance family")
    _save(fig, out / f"gap_by_family_E{E}.png")


def plot_runtime(runs, bench, out):
    d = runs[runs.benchmark == bench]
    algos = [a for a in _algos(d) if a != "NN"]
    if not algos:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    means = [d[d.algorithm == a].runtime.mean() for a in algos]
    errs = [d[d.algorithm == a].runtime.std() for a in algos]
    axes[0].bar(algos, means, yerr=np.nan_to_num(errs), color=[COLORS[a] for a in algos], capsize=3)
    axes[0].set_ylabel("runtime per run (s)")
    axes[0].set_title("Runtime (time-limited algorithms use their budget)")
    _box(axes[1], [d[d.algorithm == a].time_to_best.clip(lower=1e-4) for a in algos], algos,
         "time until the best solution was found (s)")
    axes[1].set_yscale("log")
    axes[1].set_title("Time to best solution")
    fig.suptitle(f"DMN-{bench}")
    _save(fig, out / "runtime_comparison.png")


def plot_hybrid_split(runs, bench, out):
    h = runs[(runs.benchmark == bench) & (runs.algorithm == "HYBRID")].copy()
    if h.empty or h.ga_share_actual.isna().all():
        return
    h["ga_share_actual"] = pd.to_numeric(h.ga_share_actual, errors="coerce")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].hist(100 * h.ga_share_actual.dropna(), bins=20, color=COLORS["HYBRID"])
    axes[0].axvline(50, color="k", ls="--")
    axes[0].set_xlabel("share of the run time spent in the GA (%)")
    axes[0].set_ylabel("number of runs")
    axes[0].set_title("Measured time split (target 50 / 50)")
    ev = pd.to_numeric(h.evals_ga, errors="coerce") + pd.to_numeric(h.evals_ts, errors="coerce")
    axes[1].hist(100 * pd.to_numeric(h.evals_ga, errors="coerce") / ev, bins=20, color="#7f7f7f")
    axes[1].set_xlabel("share of the evaluations spent in the GA (%)")
    axes[1].set_title("Computational effort (evaluations)")
    fig.suptitle(f"DMN-{bench}: balanced hybrid")
    _save(fig, out / "hybrid_budget_split.png")


def plot_all_algorithms(agg, out):
    d = agg[agg.time_budget == agg.time_budget.max()]
    algos = _algos(d)
    if not algos:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _box(ax, [d[d.algorithm == a].mean_gap for a in algos], algos, "per-instance mean gap (%)")
    ax.set_title("All benchmarks, endurances and settings")
    _save(fig, out / "gap_all_algorithms.png")


def plot_profile(agg, out):
    d = agg[agg.time_budget == agg.time_budget.max()]
    algos = [a for a in _algos(d) if a != "NN"]
    if not algos:
        return
    taus = np.linspace(0, max(1.0, d[d.algorithm.isin(algos)].mean_gap.quantile(0.99)), 200)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for a in algos:
        g = d[d.algorithm == a].mean_gap.values
        ax.plot(taus, [(g <= t + 1e-9).mean() for t in taus], label=a, color=COLORS[a], lw=2)
    ax.set_xlabel("gap threshold tau (%)")
    ax.set_ylabel("fraction of (instance, setting) cases with gap <= tau")
    ax.set_title("Performance profile (higher is better)")
    ax.legend()
    _save(fig, out / "performance_profile.png")


def plot_budget_study(agg, out):
    if agg.time_budget.nunique() < 2:
        return
    algos = [a for a in _algos(agg) if a not in ("NN", "LKH")]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for a in algos:
        s = agg[agg.algorithm == a].groupby("time_budget").mean_gap.mean()
        ax.plot(s.index, s.values, marker="o", label=a, color=COLORS[a])
    ax.set_xscale("log")
    ax.set_xlabel("time budget per run (s)")
    ax.set_ylabel("average gap (%)")
    ax.set_title("Budget study")
    ax.legend()
    _save(fig, out / "budget_study.png")


def make_all(results_dir="results"):
    results_dir = Path(results_dir)
    runs = load_runs(results_dir)
    agg = aggregate(runs)
    made = []
    for b in sorted(runs.benchmark.unique()):
        out = results_dir / f"DMN_{b}" / "plots"
        for E in sorted(runs[runs.benchmark == b].endurance.unique()):
            plot_gap_boxplots(runs, b, E, out)
            for p in sorted(runs[(runs.benchmark == b) & (runs.endurance == E)].pset.unique()):
                plot_makespan_boxplots(runs, b, E, p, out)
            plot_convergence(runs, b, E, out)
            plot_gap_by_setting(agg, b, E, out)
            plot_gap_by_family(agg, b, E, out)
        plot_runtime(runs, b, out)
        plot_hybrid_split(runs, b, out)
        made.append(out)
    comp = results_dir / "DMN_comparison" / "plots"
    plot_all_algorithms(agg, comp)
    plot_profile(agg, comp)
    plot_budget_study(agg, comp)
    return made + [comp]


def main(argv=None):
    p = argparse.ArgumentParser(description="Make the DMN figures.")
    p.add_argument("--results-dir", default="results")
    args = p.parse_args(argv)
    for d in make_all(args.results_dir):
        print("figures in", d, "->", len(list(d.glob("*.png"))), "files")


if __name__ == "__main__":
    main()
