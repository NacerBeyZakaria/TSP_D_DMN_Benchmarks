"""Structure rules, one-drone rule and drone endurance (landing vs hovering)."""
import unittest
from _helpers import tiny_instance
from benchmarks.dmn_feasibility import (check_solution, evaluate_checked, sortie_endurance_ok)
from benchmarks.dmn_settings import get_setting
from benchmarks.dmn_solution import DMNSolution

TRUCK = {(0, 1): 10, (1, 2): 5, (2, 4): 8}


def ok(sol, inst, pset, E=100):
    return check_solution(sol, inst, get_setting(pset), E)


class TestStructure(unittest.TestCase):
    def setUp(self):
        self.inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6}, eligible=(2, 3))

    def test_valid(self):
        self.assertTrue(ok(DMNSolution([0, 1, 2, 4], [(1, 3, 2)]), self.inst, 3)[0])

    def test_unserved_customer(self):
        self.assertFalse(ok(DMNSolution([0, 1, 4], []), self.inst, 3)[0])

    def test_ineligible_customer_by_drone(self):
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6}, eligible=(2,))
        res = ok(DMNSolution([0, 1, 2, 4], [(1, 3, 2)]), inst, 3)
        self.assertFalse(res[0])
        self.assertIn("eligible", res[1])

    def test_customer_served_twice(self):
        self.assertFalse(ok(DMNSolution([0, 1, 2, 3, 4], [(1, 3, 2)]), self.inst, 3)[0])

    def test_rendezvous_before_launch(self):
        self.assertFalse(ok(DMNSolution([0, 1, 2, 4], [(2, 3, 1)]), self.inst, 3)[0])

    def test_one_drone_no_overlapping_sorties(self):
        inst = tiny_instance({}, {}, n=4, eligible=(3, 4))
        sol = DMNSolution([0, 1, 2, 5], [(0, 3, 2), (1, 4, 5)])       # 0..2 and 1..5 cross
        res = check_solution(sol, inst, get_setting(3), 1000)
        self.assertFalse(res[0])
        self.assertIn("overlap", res[1])

    def test_touching_sorties_are_allowed(self):
        inst = tiny_instance({}, {}, n=4, eligible=(3, 4))
        sol = DMNSolution([0, 1, 2, 5], [(0, 3, 1), (1, 4, 2)])       # recover at 1, relaunch at 1
        self.assertTrue(check_solution(sol, inst, get_setting(3), 1000)[0])

    def test_loops_only_where_the_setting_allows_them(self):
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 1)])
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 1): 4}, eligible=(2, 3))
        self.assertFalse(ok(sol, inst, 3)[0])
        self.assertTrue(ok(sol, inst, 5)[0])

    def test_no_loop_while_the_drone_is_away(self):
        inst = tiny_instance(TRUCK, {}, n=4, eligible=(3, 4))
        sol = DMNSolution([0, 1, 2, 5], [(0, 3, 5), (1, 4, 1)])       # loop at 1 inside sortie 0..5
        self.assertFalse(check_solution(sol, inst, get_setting(5), 1000)[0])

    def test_loop_not_allowed_at_the_start_depot(self):
        sol = DMNSolution([0, 1, 2, 4], [(0, 3, 0)])
        self.assertFalse(ok(sol, self.inst, 5)[0])


class TestEndurance(unittest.TestCase):
    def test_landing_vs_hovering(self):
        # truck needs 15 between launch and rendezvous, drone flies 5 and waits for the truck
        inst = tiny_instance({(0, 1): 10, (1, 2): 15, (2, 4): 8}, {(1, 3): 2, (3, 2): 3})
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 2)])
        self.assertTrue(check_solution(sol, inst, get_setting(3), 10)[0])    # landing: 5 + 1 <= 10
        res = check_solution(sol, inst, get_setting(4), 10)                  # hovering: 15 + 1 > 10
        self.assertFalse(res[0])
        self.assertIn("uses", res[1])
        self.assertTrue(check_solution(sol, inst, get_setting(4), 16)[0])

    def test_flight_too_long_for_both(self):
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6})
        sol = DMNSolution([0, 1, 2, 4], [(1, 3, 2)])
        self.assertFalse(check_solution(sol, inst, get_setting(3), 10)[0])   # 10 + 1 > 10
        self.assertTrue(check_solution(sol, inst, get_setting(3), 11)[0])    # 10 + 1 <= 11 (exact limit)

    def test_launch_time_does_not_count_in_the_filter(self):
        self.assertTrue(sortie_endurance_ok(get_setting(3), 11.0, 10.0))     # flight + sigma_R only
        self.assertFalse(sortie_endurance_ok(get_setting(3), 10.9, 10.0))

    def test_no_battery_limit_in_setting_9(self):
        self.assertTrue(sortie_endurance_ok(get_setting(9), 1.0, 1e6))

    def test_loops_use_flight_plus_recovery(self):
        self.assertTrue(sortie_endurance_ok(get_setting(8), 5.0, 4.0, loop=True))
        self.assertFalse(sortie_endurance_ok(get_setting(8), 4.5, 4.0, loop=True))

    def test_evaluate_checked_raises_on_infeasible(self):
        inst = tiny_instance(TRUCK, {(1, 3): 4, (3, 2): 6})
        with self.assertRaises(ValueError):
            evaluate_checked(DMNSolution([0, 1, 2, 4], [(1, 3, 2)]), inst, get_setting(3), 10)
        self.assertAlmostEqual(
            evaluate_checked(DMNSolution([0, 1, 2, 4], [(1, 3, 2)]), inst, get_setting(3), 11), 30.0)


if __name__ == "__main__":
    unittest.main()
