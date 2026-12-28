"""The exact CP-SAT model must reproduce the PUBLISHED optimal values (independent confirmation of
both the model and the reference data) on cases that it can prove quickly."""
import os
import tempfile
import unittest
import _helpers  # noqa: F401
from _helpers import DATA_DIR

try:
    import ortools  # noqa: F401
    HAVE_ORTOOLS = True
except ImportError:
    HAVE_ORTOOLS = False

if HAVE_ORTOOLS:
    from benchmarks import dmn_exact as X
    from benchmarks.dmn_reader import load_benchmark
    from benchmarks.dmn_settings import get_setting


@unittest.skipUnless(HAVE_ORTOOLS, "ortools not installed (pip install ortools)")
class TestExactSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b1 = load_benchmark("B1", DATA_DIR)
        cls.b2 = load_benchmark("B2", DATA_DIR)

    def check(self, bm, name, pset, E, limit=60):
        ref = bm.reference(E, name, pset).optimum
        r = X.solve_exact(bm.instances[name], get_setting(pset), E, time_limit=limit, cp_workers=1)
        self.assertTrue(r["verified"], r["message"])
        self.assertGreaterEqual(r["makespan"], ref - 1e-4, "exact solution below the published optimum")
        self.assertEqual(r["status"], "OPTIMAL", (name, pset, E))
        self.assertAlmostEqual(r["makespan"], ref, delta=1e-4, msg=(name, pset, E))

    def test_landing_setting(self):
        self.check(self.b2, "P1", 3, 20)

    def test_loops_with_landing(self):
        self.check(self.b2, "P2", 5, 20)
        self.check(self.b2, "P2", 7, 20)

    def test_loops_without_battery_limit_or_hovering_variants(self):
        self.check(self.b2, "P2", 6, 20)

    def test_benchmark_b1_and_endurance_40(self):
        self.check(self.b1, "20140810T123440v6", 3, 40)

    def test_command_line_writes_a_comparison_with_the_published_value(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as tmp:
            rc = X.main(["--benchmark", "B2", "--instances", "P1", "--psets", "3", "--time-limit", "30",
                         "--cp-workers", "1", "--data-dir", DATA_DIR, "--results-dir", tmp])
            self.assertEqual(rc, 0)
            df = pd.read_csv(os.path.join(tmp, "DMN_exact", "dmn_exact_runs.csv"))
            self.assertEqual(int(df.matches_published.iloc[0]), 1)
            self.assertEqual(int(df.proved_optimal.iloc[0]), 1)
            self.assertTrue(os.path.exists(os.path.join(tmp, "DMN_exact", "dmn_exact_summary.md")))
            with self.assertRaises(SystemExit):                     # no silent overwrite
                X.main(["--benchmark", "B2", "--instances", "P1", "--psets", "3", "--data-dir", DATA_DIR,
                        "--results-dir", tmp])


if __name__ == "__main__":
    unittest.main()