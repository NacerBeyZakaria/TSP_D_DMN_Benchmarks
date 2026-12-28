"""Optimality gap, aggregation, Holm correction, Nemenyi critical difference, runner plumbing."""
import math
import os
import tempfile
import unittest
import _helpers  # noqa: F401
import pandas as pd
from benchmarks import dmn_analysis as A
from benchmarks import dmn_experiment as X


class TestGap(unittest.TestCase):
    def test_gap_percent(self):
        self.assertAlmostEqual(X.gap_percent(110.0, 100.0), 10.0)
        self.assertAlmostEqual(X.gap_percent(100.0, 100.0), 0.0)
        self.assertEqual(X.gap_percent(100.0 - 1e-12, 100.0), 0.0)        # float noise clamped
        self.assertLess(X.gap_percent(99.0, 100.0), 0)                     # real negative gap kept

    def test_aggregate_and_gap_summary(self):
        rows = []
        for alg, vals in (("GA", [100.0, 102.0, 104.0]), ("TS", [100.0, 100.0, 100.0])):
            for seed, v in enumerate(vals):
                rows.append(dict(benchmark="B2", family="B2", instance="P0", endurance=20, pset=3,
                                 time_budget=1.0, algorithm=alg, seed=seed, makespan=v, optimum=100.0,
                                 gap_pct=X.gap_percent(v, 100.0), reached_optimum=int(v <= 100.0),
                                 below_reference=0, runtime=1.0, time_to_best=0.1, iterations=10,
                                 evaluations=100, feasibility_rate=0.5, final_feasible=1,
                                 n_sorties=2, n_loops=0))
        agg = A.aggregate(pd.DataFrame(rows))
        ga = agg[agg.algorithm == "GA"].iloc[0]
        self.assertAlmostEqual(ga.best_makespan, 100.0)
        self.assertAlmostEqual(ga.mean_makespan, 102.0)
        self.assertAlmostEqual(ga.worst_makespan, 104.0)
        self.assertAlmostEqual(ga.std_makespan, 2.0)
        self.assertAlmostEqual(ga.mean_gap, 2.0)
        self.assertAlmostEqual(ga.pct_runs_at_optimum, 100.0 / 3)
        self.assertEqual(ga.reached_optimum_best, 1)
        gs = A.gap_summary(agg)
        self.assertAlmostEqual(gs[gs.algorithm == "TS"].avg_gap.iloc[0], 0.0)
        self.assertAlmostEqual(gs[gs.algorithm == "GA"].pct_instances_at_optimum.iloc[0], 100.0)

    def test_holm(self):
        out = A.holm([0.01, 0.04, 0.03])
        self.assertTrue(all(abs(a - b) < 1e-12 for a, b in zip(out, [0.03, 0.06, 0.06])))
        self.assertTrue(math.isnan(A.holm([float("nan"), 0.5])[0]))

    def test_nemenyi_critical_difference_matches_demsar_table(self):
        # Demsar (2006): q_0.05 = 2.343 for k = 3 algorithms -> CD = 2.343 * sqrt(12 / (6 N))
        self.assertAlmostEqual(A.nemenyi_cd(3, 10), 2.343 * math.sqrt(12 / 60), delta=0.01)

    def test_statistics_detect_a_clear_winner(self):
        rows = []
        for i in range(12):
            for alg, g in (("A", 0.0), ("B", 1.0 + 0.01 * i), ("C", 2.0 + 0.01 * i)):
                rows.append(dict(benchmark="B2", endurance=20, pset=3, time_budget=1.0,
                                 instance=f"P{i}", algorithm=alg, mean_gap=g))
        st = A.statistics(pd.DataFrame(rows))
        fr = st[st.test == "friedman"].iloc[0]
        self.assertLess(fr.p_value, 0.001)
        w = st[(st.test == "wilcoxon") & (st.group == "A vs B")].iloc[0]
        self.assertEqual(w.a_better, 12)


class TestRunnerPlumbing(unittest.TestCase):
    def test_task_list(self):
        args = X.parse_args(["--benchmark", "B1", "--psets", "3", "--algorithms", "GA", "LKH",
                             "--seeds", "2", "--data-dir", _helpers.DATA_DIR])
        tasks, skipped = X.build_tasks(args)
        self.assertEqual(len(tasks), 36 * (2 + 1))                # GA x 2 seeds + LKH x 1
        self.assertEqual(skipped, 0)

    def test_setting_9_at_endurance_40_is_skipped(self):
        args = X.parse_args(["--benchmark", "B2", "--endurance", "40", "--psets", "9", "--algorithms", "GA",
                             "--seeds", "1", "--data-dir", _helpers.DATA_DIR])
        tasks, skipped = X.build_tasks(args)
        self.assertEqual(tasks, [])
        self.assertEqual(skipped, 100)

    def test_run_task_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--benchmark", "B2", "--psets", "3", "--algorithms", "GA", "NN", "--seeds", "2",
                    "--time-limit", "0.1", "--instances", "P0", "P1", "--data-dir", _helpers.DATA_DIR,
                    "--results-dir", tmp]
            self.assertEqual(X.main(argv), 0)
            path = os.path.join(tmp, "DMN_B2", "dmn_runs.csv")
            n1 = len(pd.read_csv(path))
            self.assertEqual(n1, 2 * (2 + 1))
            self.assertEqual(X.main(argv + ["--resume"]), 0)           # nothing left to do
            self.assertEqual(len(pd.read_csv(path)), n1)
            with self.assertRaises(SystemExit):                        # refuses to overwrite silently
                X.main(argv)

    def test_failed_runs_are_recorded_not_hidden(self):
        row = X.run_task(("B2", "NOT_AN_INSTANCE", 20, 3, "GA", 0, 0.1, _helpers.DATA_DIR, {}))
        self.assertNotEqual(row["error"], "")
        self.assertEqual(row["final_feasible"], 0)


if __name__ == "__main__":
    unittest.main()
