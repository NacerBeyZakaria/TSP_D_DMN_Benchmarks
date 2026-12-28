"""Algorithms: feasibility of every result, no value below the published optimum, exact
reproducibility with an evaluation budget, and the 50/50 budget of the hybrid."""
import unittest
from _helpers import DATA_DIR
from benchmarks.dmn_algorithms import ALGORITHMS, run_algorithm
from benchmarks.dmn_encoding import Problem
from benchmarks.dmn_feasibility import evaluate_checked
from benchmarks.dmn_reader import load_benchmark
from benchmarks.dmn_settings import get_setting


class TestAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b1 = load_benchmark("B1", DATA_DIR)
        cls.b2 = load_benchmark("B2", DATA_DIR)

    def cases(self):
        yield self.b1, self.b1.names()[5], 3
        yield self.b2, "P7", 4
        yield self.b2, "P11", 8          # loops allowed + hovering

    def test_every_algorithm_returns_a_verified_feasible_solution(self):
        for bm, name, pset in self.cases():
            prob = Problem(bm.instances[name], get_setting(pset), 20)
            opt = bm.reference(20, name, pset).optimum
            for alg in ALGORITHMS:
                r = run_algorithm(alg, prob, 1, 0.3)
                val = evaluate_checked(r.best_solution, prob.inst, prob.setting, prob.E)
                self.assertAlmostEqual(val, r.best_makespan, places=9)
                self.assertGreaterEqual(r.best_makespan, opt - 1e-6, (alg, name, pset))
                self.assertTrue(r.final_feasible)
                self.assertGreater(r.evaluations, 0)

    def test_stochastic_algorithms_respect_the_time_budget(self):
        prob = Problem(self.b2.instances["P2"], get_setting(3), 20)
        for alg in ("GA", "TS", "HYBRID", "ALNS"):
            r = run_algorithm(alg, prob, 0, 0.5)
            self.assertLess(r.runtime, 0.5 + 0.15, alg)
            self.assertGreaterEqual(r.runtime, 0.5)

    def test_same_seed_same_result_with_an_evaluation_budget(self):
        prob = Problem(self.b1.instances[self.b1.names()[2]], get_setting(4), 20)
        for alg in ("GA", "TS", "HYBRID", "ALNS"):
            a = run_algorithm(alg, prob, 5, 100.0, max_evals=3000)
            b = run_algorithm(alg, prob, 5, 100.0, max_evals=3000)
            self.assertEqual((a.best_solution.route, a.best_solution.sorties),
                             (b.best_solution.route, b.best_solution.sorties), alg)

    def test_different_seeds_explore_differently(self):
        prob = Problem(self.b2.instances["P0"], get_setting(8), 20)
        outcomes = {run_algorithm("GA", prob, s, 100.0, max_evals=1500).best_makespan for s in range(6)}
        self.assertGreater(len(outcomes), 1)

    def test_hybrid_budget_is_split_50_50_in_time(self):
        prob = Problem(self.b2.instances["P4"], get_setting(3), 20)
        r = run_algorithm("HYBRID", prob, 2, 1.0)
        share = r.extra["ga_share_actual"]
        self.assertAlmostEqual(share, 0.5, delta=0.03)
        self.assertAlmostEqual(r.extra["ga_time"] + r.extra["ts_time"], r.runtime, delta=0.05)
        self.assertLess(r.extra["max_step_ms_ga"], 100)       # no component hogs the clock
        self.assertLess(r.extra["max_step_ms_ts"], 100)
        self.assertGreater(r.extra["evals_ga"], 0)
        self.assertGreater(r.extra["evals_ts"], 0)

    def test_hybrid_budget_is_split_50_50_in_evaluations_when_replicating(self):
        prob = Problem(self.b2.instances["P4"], get_setting(3), 20)
        r = run_algorithm("HYBRID", prob, 2, 100.0, max_evals=4000)
        self.assertLess(abs(r.extra["evals_ga"] - r.extra["evals_ts"]), 200)

    def test_hybrid_rejects_a_silly_share(self):
        prob = Problem(self.b2.instances["P4"], get_setting(3), 20)
        with self.assertRaises(ValueError):
            run_algorithm("HYBRID", prob, 0, 0.1, ga_share=1.0)

    def test_unknown_algorithm(self):
        prob = Problem(self.b2.instances["P4"], get_setting(3), 20)
        with self.assertRaises(ValueError):
            run_algorithm("XYZ", prob, 0, 0.1)


if __name__ == "__main__":
    unittest.main()
