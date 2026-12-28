"""VALIDATION AGAINST THE PUBLISHED RESULTS: every one of the 2,312 reference solutions must
be judged feasible by our checker and must reproduce its published optimal value."""
import dataclasses
import unittest
from _helpers import DATA_DIR
from benchmarks.dmn_evaluator import makespan
from benchmarks.dmn_feasibility import check_solution
from benchmarks.dmn_reader import load_benchmark
from benchmarks.dmn_settings import get_setting


class TestPublishedSolutions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bms = [load_benchmark(b, DATA_DIR) for b in ("B1", "B2")]

    def test_all_2312_values_and_feasibility(self):
        total = bad = 0
        for bm in self.bms:
            for (E, name, p), ref in bm.references.items():
                inst, st = bm.instances[name], get_setting(p)
                ok, msg = check_solution(ref.solution, inst, st, E)
                v = makespan(ref.solution, inst, st)
                total += 1
                if not ok or abs(v - ref.optimum) > 1e-5:
                    bad += 1
        self.assertEqual(total, 2312)
        self.assertEqual(bad, 0)

    def test_table1_flags_for_settings_7_and_8_are_the_ones_of_the_data(self):
        """The paper's text swaps the launch time at the depot of settings 7 and 8; the data
        follow Table 1. Flipping the flag must break the reproduction of published values."""
        for p in (7, 8):
            st = get_setting(p)
            flipped = dataclasses.replace(st, launch_depot=not st.launch_depot)
            mismatches = 0
            for bm in self.bms:
                for (E, name, pp), ref in bm.references.items():
                    if pp == p and ref.solution.sorties:
                        if abs(makespan(ref.solution, bm.instances[name], flipped) - ref.optimum) > 1e-5:
                            mismatches += 1
            self.assertGreater(mismatches, 0, f"flag of setting {p} is not identifiable")

    def test_endurance_is_tight_for_some_published_solutions(self):
        """Lowering E by 1 minute must make some published solutions infeasible, otherwise
        the endurance rule would not be tested by the reference data."""
        tight = 0
        for bm in self.bms:
            for (E, name, p), ref in bm.references.items():
                st = get_setting(p)
                if st.battery and not check_solution(ref.solution, bm.instances[name], st, E - 1)[0]:
                    tight += 1
        self.assertGreater(tight, 50)


if __name__ == "__main__":
    unittest.main()
