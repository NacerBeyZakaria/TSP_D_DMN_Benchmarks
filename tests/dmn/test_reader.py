import unittest
from _helpers import DATA_DIR, ROOT  # noqa: F401
from benchmarks.dmn_reader import DMNBenchmark, load_benchmark


class TestReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b1 = load_benchmark("B1", DATA_DIR)
        cls.b2 = load_benchmark("B2", DATA_DIR)

    def test_instance_counts_and_sizes(self):
        self.assertEqual(len(self.b1.instances), 36)
        self.assertEqual(len(self.b2.instances), 100)
        for inst in self.b1.instances.values():
            self.assertEqual(inst.n, 10)
            self.assertEqual(inst.tauT.shape, (12, 12))
            self.assertEqual(inst.tauD.shape, (12, 12))
        for inst in self.b2.instances.values():
            self.assertEqual(inst.n, 9)
            self.assertEqual(inst.tauT.shape, (11, 11))

    def test_eligible_customers(self):
        for inst in self.b1.instances.values():           # Cprime.csv: 8 or 9 eligible of 10
            self.assertIn(len(inst.eligible), (8, 9))
            self.assertTrue(set(inst.eligible) <= set(range(1, 11)))
        for inst in self.b2.instances.values():           # no Cprime.csv: all eligible
            self.assertEqual(inst.eligible, list(range(1, 10)))

    def test_end_depot_row_is_zero(self):
        for inst in list(self.b1.instances.values())[:5] + list(self.b2.instances.values())[:5]:
            self.assertTrue((inst.tauT[-1, :] == 0).all())
            self.assertTrue((inst.tauD[-1, :] == 0).all())

    def test_reference_solution_counts(self):
        self.assertEqual(self.b1.endurances(), [20, 40])
        self.assertEqual(self.b1.psets(20), list(range(1, 10)))
        self.assertEqual(self.b1.psets(40), list(range(1, 9)))       # no Pset9 at E=40
        total = len(self.b1.references) + len(self.b2.references)
        self.assertEqual(total, 324 + 288 + 900 + 800)

    def test_every_instance_has_references_and_vice_versa(self):
        for bm in (self.b1, self.b2):
            for name in bm.instances:
                for E in (20, 40):
                    for p in range(1, 9):
                        self.assertIsNotNone(bm.reference(E, name, p), (name, E, p))
            for (E, name, p) in bm.references:
                self.assertIn(name, bm.instances)

    def test_missing_archive_gives_clear_error(self):
        with self.assertRaises(FileNotFoundError) as cm:
            DMNBenchmark("B1", data_dir=ROOT)
        self.assertIn("DMN", str(cm.exception))

    def test_bad_benchmark_name(self):
        with self.assertRaises(ValueError):
            DMNBenchmark("B3", DATA_DIR)


if __name__ == "__main__":
    unittest.main()
