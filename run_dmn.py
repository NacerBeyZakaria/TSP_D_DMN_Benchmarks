#!/usr/bin/env python
"""Single entry point of the DMN-B1 / DMN-B2 module.   python run_dmn.py <command> [options]

  validate     recompute the 2,312 published solutions with the evaluator (must all match)
  test         run the unit tests
  pilot        small pilot study (several time budgets) used to choose the time budget
  experiment   the real experiment (see  python run_dmn.py experiment --help)
  exact        exact solver (OR-Tools CP-SAT) on small instances, compared with the published optima
  analyze      tables, gaps and statistical tests from the run files
  plots        all figures
Run it from anywhere: the working directory is switched to the folder of this file.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

PILOT_DEFAULTS = ["--benchmark", "both", "--endurance", "20", "--psets", "3", "4", "8",
                  "--sample", "4", "--seeds", "3", "--time-limit", "0.25", "0.5", "1.0",
                  "--results-dir", "results_pilot", "--overwrite"]


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "validate":
        from benchmarks.dmn_validate import main as f
        return f(rest)
    if cmd == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests", "dmn"))
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    if cmd == "experiment":
        from benchmarks.dmn_experiment import main as f
        return f(rest)
    if cmd == "exact":
        from benchmarks.dmn_exact import main as f
        return f(rest)
    if cmd == "pilot":
        from benchmarks.dmn_experiment import main as f
        return f(PILOT_DEFAULTS + rest)
    if cmd == "analyze":
        from benchmarks.dmn_analysis import main as f
        return f(rest) or 0
    if cmd == "plots":
        from benchmarks.dmn_plots import main as f
        return f(rest) or 0
    print(f"unknown command '{cmd}'\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main())