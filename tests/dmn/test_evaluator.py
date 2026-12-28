"""Hand-computed timing examples: launch, synchronization (who waits), loops, end-depot loops."""
import unittest
from _helpers import tiny_instance
from benchmarks.dmn_evaluator import makespan, simulate
from benchmarks.dmn_settings import get_setting
from benchmarks.dmn_solution import DMNSolution

TRUCK = {(0, 1): 10, (1, 2): 5, (2, 4): 8}


class TestTiming(unittest.TestCase):
    def test_truck_only(self):
        inst = tiny_instance(TRUCK, {}, eligible=())
        sol = DMNSolution([0, 1, 2, 3, 4], [])
        inst.tauT[2, 3], inst.tauT[3, 4] = 4, 6
        self.assertAlmostEqual(makespan(sol, inst, get_setting(3)), 10 + 5 + 4 + 6)

    def test_truck_waits_for_the_drone(self):
        # launch at 1 (10 + sigma_L 1 = 11), drone back at 2 at 11 + 4 + 6 = 21,
        # truck there at 16 -> waits until 21, recovery +1 = 22, then +8 = 30
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6})
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 2)])
        self.assertAlmostEqual(makespan(sol, inst, get_setting(3)), 30.0)

    def test_drone_waits_for_the_truck(self):
        # drone back at 11 + 1 + 1 = 13 < truck 16 -> recovery 17, then +8 = 25
        inst = tiny_instance(TRUCK, {(1, 3): 1, (3, 2): 1})
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 2)])
        self.assertAlmostEqual(makespan(sol, inst, get_setting(3)), 25.0)

    def test_launch_time_at_the_start_depot_depends_on_the_setting(self):
        inst = tiny_instance(TRUCK, {(0, 3): 3, (3, 2): 3})
        sol = DMNSolution([0, 1, 2, 4], [(0, 3, 2)])
        self.assertAlmostEqual(makespan(sol, inst, get_setting(3)), 25.0)   # launch charged
        self.assertAlmostEqual(makespan(sol, inst, get_setting(1)), 24.0)   # not charged

    def test_sigma_zero_settings(self):
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6})
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 2)])
        # no launch / recovery times: drone back at 10 + 10 = 20 > truck 15 -> 20 + 8 = 28
        self.assertAlmostEqual(makespan(sol, inst, get_setting(6)), 28.0)

    def test_loops(self):
        inst = tiny_instance(TRUCK, {(1, 3): 2, (3, 1): 2})
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 1)])
        self.assertAlmostEqual(makespan(sol, inst, get_setting(5)), 23 + 4)      # sigma = 0
        self.assertAlmostEqual(makespan(sol, inst, get_setting(7)), 23 + 1 + 4 + 1)

    def test_loop_at_the_end_depot_uses_the_start_depot_row(self):
        inst = tiny_instance(TRUCK, {(0, 3): 3, (3, 4): 2})      # D[4, :] is 0 like in the files
        sol = DMNSolution([0, 1, 2, 4], [(4, 3, 4)])
        self.assertAlmostEqual(makespan(sol, inst, get_setting(5)), 23 + 3 + 2)
        self.assertAlmostEqual(makespan(sol, inst, get_setting(8)), 23 + 1 + 3 + 2 + 1)

    def test_recovery_and_relaunch_at_the_same_node(self):
        inst = tiny_instance({**TRUCK, (1, 3): 3}, {(0, 3): 1, (3, 1): 1, (1, 3): 1, (3, 2): 1},
                             n=3, eligible=(3,))
        sol = DMNSolution([0, 1, 2, 4], [(0, 3, 1)])
        res = simulate(sol, inst, get_setting(3))
        self.assertEqual([r.kind for r in res.records], ["n"])

    def test_records_report_flight_and_duration(self):
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6})
        rec = simulate(DMNSolution([0, 1, 2, 4], [(1, 3, 2)]), inst, get_setting(4)).records[0]
        self.assertAlmostEqual(rec.flight, 10.0)
        self.assertAlmostEqual(rec.duration, 11.0)       # launch done (t=11) -> recovery done (t=22)


if __name__ == "__main__":
    unittest.main()
