import unittest
import _helpers  # noqa: F401
from benchmarks.dmn_solution import DMNSolution, format_solution, parse_solution_string


class TestSolutionNotation(unittest.TestCase):
    def test_parse_normal_and_loop(self):
        s = parse_solution_string(" 0 6 8 7 9 5 10 (6 4 8) (8 3 9) (10 1 10) ")
        self.assertEqual(s.route, [0, 6, 8, 7, 9, 5, 10])
        self.assertEqual(s.normal_sorties, [(6, 4, 8), (8, 3, 9)])
        self.assertEqual(s.loops, [(10, 1, 10)])
        self.assertEqual(s.drone_customers(), [4, 3, 1])

    def test_round_trip(self):
        text = "0 4 2 9 10 3 1 7 5 6 11 (0 8 7)"
        self.assertEqual(format_solution(parse_solution_string(text)), text)

    def test_truck_only(self):
        s = parse_solution_string("0 1 2 3 4")
        self.assertEqual(s.sorties, [])

    def test_bad_strings(self):
        with self.assertRaises(ValueError):
            parse_solution_string("   ")
        with self.assertRaises(ValueError):
            parse_solution_string("0 1 2 (1 3)")

    def test_copy_is_independent(self):
        s = DMNSolution([0, 1, 2], [(0, 1, 2)])
        t = s.copy()
        t.route.append(9)
        self.assertEqual(s.route, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
