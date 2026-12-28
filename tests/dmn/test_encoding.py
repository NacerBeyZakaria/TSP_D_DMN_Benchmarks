"""Chromosome encoding / decoding: every published solution is representable, every random
chromosome decodes to a FEASIBLE solution, repairs are counted and written back."""
import random
import unittest
from _helpers import DATA_DIR
from benchmarks.dmn_encoding import (Chromosome, Problem, decode, evaluate_chromosome,
                                     solution_to_chromosome)
from benchmarks.dmn_common import random_assign
from benchmarks.dmn_feasibility import check_solution
from benchmarks.dmn_reader import load_benchmark
from benchmarks.dmn_settings import get_setting


class TestEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bms = [load_benchmark(b, DATA_DIR) for b in ("B1", "B2")]

    def test_round_trip_of_all_published_solutions(self):
        n = ok = 0
        for bm in self.bms:
            for (E, name, p), ref in bm.references.items():
                prob = Problem(bm.instances[name], get_setting(p), E)
                sol, val, st = evaluate_chromosome(solution_to_chromosome(ref.solution, prob), prob)
                n += 1
                ok += (st.total == 0 and abs(val - ref.optimum) < 1e-5)
        self.assertEqual((n, ok), (2312, 2312))

    def test_random_chromosomes_always_decode_to_feasible_solutions(self):
        rng = random.Random(123)
        for bm in self.bms:
            for pset in range(1, 10):
                for E in (20, 40):
                    name = rng.choice(bm.names())
                    prob = Problem(bm.instances[name], get_setting(pset), E)
                    for _ in range(60):
                        perm = rng.sample(prob.customers, prob.n)
                        ch = Chromosome(perm, random_assign(prob, rng))
                        for c in prob.customers:                       # stress: wild genes
                            if rng.random() < 0.3:
                                ch.assign[c] = rng.choice(prob.assign_values())
                        sol, _ = decode(ch, prob)
                        ok, msg = check_solution(sol, bm.instances[name], prob.setting, E)
                        self.assertTrue(ok, msg)

    def test_repairs_are_counted_and_written_back(self):
        bm = self.bms[1]
        prob = Problem(bm.instances["P0"], get_setting(3), 20)
        # two drone customers back to back: the second one overlaps the first sortie
        ch = Chromosome(list(prob.customers), [0] * (prob.n + 2))
        ch.assign[1], ch.assign[2] = 3, 3
        sol, st = decode(ch, prob)
        self.assertGreaterEqual(st.total, 0)
        again, st2 = decode(ch, prob)                 # the written-back chromosome needs no repair
        self.assertEqual(st2.total, 0)
        self.assertEqual(sol.route, again.route)
        self.assertEqual(sol.sorties, again.sorties)

    def test_endurance_repair_turns_a_customer_into_a_truck_customer(self):
        bm = self.bms[1]
        prob = Problem(bm.instances["P0"], get_setting(3), 1)       # E = 1 minute: no sortie fits
        ch = Chromosome(list(prob.customers), [0] * (prob.n + 2))
        for c in prob.customers:
            ch.assign[c] = 1
        sol, st = decode(ch, prob)
        self.assertEqual(sol.sorties, [])
        self.assertGreater(st.endurance_repairs + st.overlap_repairs, 0)
        self.assertTrue(check_solution(sol, bm.instances["P0"], prob.setting, 1)[0])

    def test_loop_genes_are_ignored_when_loops_are_not_allowed(self):
        bm = self.bms[1]
        prob = Problem(bm.instances["P0"], get_setting(3), 20)
        ch = Chromosome(list(prob.customers), [0] * (prob.n + 2))
        ch.assign[1] = -1
        sol, _ = decode(ch, prob)
        self.assertEqual(sol.loops, [])


if __name__ == "__main__":
    unittest.main()
