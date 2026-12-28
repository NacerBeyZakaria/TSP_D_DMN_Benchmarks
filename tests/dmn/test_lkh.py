"""LKH / route-first method: exact tour, exact split of a fixed tour (vs exhaustive search)."""
import itertools
import os
import shutil
import unittest
from _helpers import DATA_DIR
from benchmarks.dmn_encoding import Problem
from benchmarks.dmn_evaluator import simulate
from benchmarks.dmn_feasibility import check_solution
from benchmarks.dmn_lkh import best_split, held_karp_tour, lkh_tour, run_lkh, tour_time
from benchmarks.dmn_reader import load_benchmark
from benchmarks.dmn_settings import get_setting
from benchmarks.dmn_solution import DMNSolution


def exhaustive_split(order, prob):
    """Best makespan over EVERY feasible set of non-overlapping sorties on a fixed tour."""
    pi = [0] + list(order) + [prob.end]
    m = len(pi)
    cand = [(p, q, r) for p in range(m) for r in range(p + 2, m) for q in range(p + 1, r)
            if pi[q] in prob.eligible and pi[p] != prob.end and pi[r] != 0]
    best = [float("inf")]

    def rec(idx, chosen, covered_end, used):
        drone = {q for _, q, _ in chosen}
        route = [0] + [pi[u] for u in range(1, m - 1) if u not in drone] + [prob.end]
        sol = DMNSolution(route, [(pi[p], pi[q], pi[r]) for p, q, r in chosen])
        if check_solution(sol, prob.inst, prob.setting, prob.E)[0]:
            best[0] = min(best[0], simulate(sol, prob.inst, prob.setting).makespan)
        for k in range(idx, len(cand)):
            p, q, r = cand[k]
            if p >= covered_end and q not in used:
                rec(k + 1, chosen + [(p, q, r)], r, used | {q})

    rec(0, [], 0, frozenset())
    return best[0]


class TestLKHMethod(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b2 = load_benchmark("B2", DATA_DIR)
        cls.b1 = load_benchmark("B1", DATA_DIR)

    def test_held_karp_is_the_optimal_tour(self):
        prob = Problem(self.b2.instances["P3"], get_setting(3), 20)
        best = min(tour_time(list(p), prob) for p in itertools.permutations(prob.customers))
        self.assertAlmostEqual(tour_time(held_karp_tour(prob), prob), best, places=9)

    def test_split_is_optimal_for_the_tour_in_every_kind_of_setting(self):
        for name in ("P0", "P1", "P2"):
            for pset in (1, 2, 3, 4, 5, 9):
                prob = Problem(self.b2.instances[name], get_setting(pset), 20)
                order = held_karp_tour(prob)
                sol, val = best_split(order, prob)
                self.assertAlmostEqual(val, exhaustive_split(order, prob), places=6, msg=(name, pset))
                self.assertAlmostEqual(val, simulate(sol, prob.inst, prob.setting).makespan, places=6)
                self.assertTrue(check_solution(sol, prob.inst, prob.setting, 20)[0])

    def test_run_is_deterministic_feasible_and_never_below_the_optimum(self):
        for bm, name in ((self.b1, self.b1.names()[0]), (self.b2, "P5")):
            for pset in (3, 4, 8):
                prob = Problem(bm.instances[name], get_setting(pset), 20)
                a, b = run_lkh(prob, 0, 1.0), run_lkh(prob, 7, 1.0)
                self.assertEqual(a.best_makespan, b.best_makespan)
                self.assertGreaterEqual(a.best_makespan, bm.reference(20, name, pset).optimum - 1e-9)
                self.assertEqual(a.extra["tour_source"], 0)            # 0 = exact Held-Karp tour

    def test_missing_lkh_executable_is_reported(self):
        prob = Problem(self.b2.instances["P0"], get_setting(3), 20)
        with self.assertRaises(FileNotFoundError):
            run_lkh(prob, 0, 1.0, lkh_path="/no/such/LKH")

    @unittest.skipUnless(os.environ.get("LKH_PATH") or shutil.which("LKH"),
                         "LKH executable not available (set LKH_PATH to test the wrapper)")
    def test_lkh_wrapper_returns_a_permutation(self):
        prob = Problem(self.b2.instances["P0"], get_setting(3), 20)
        order = lkh_tour(prob, os.environ.get("LKH_PATH") or "LKH")
        self.assertEqual(sorted(order), prob.customers)


if __name__ == "__main__":
    unittest.main()
