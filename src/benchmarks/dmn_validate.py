"""Validation report: recompute all published reference solutions with OUR evaluator.

For every (benchmark, endurance, setting) it prints how many published solutions are judged
feasible by dmn_feasibility and how many reproduce their published optimal value exactly
(tolerance 1e-5). Expected result: 2312 / 2312 everywhere. Anything else means the rules of the
code differ from the benchmark's and NO experiment should be trusted.
"""
import argparse
import sys
from collections import defaultdict

from .dmn_evaluator import makespan
from .dmn_feasibility import check_solution
from .dmn_reader import BENCHMARKS, DEFAULT_DATA_DIR, load_benchmark
from .dmn_settings import get_setting


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate the evaluator against the published solutions.")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args(argv)
    stats = defaultdict(lambda: [0, 0, 0])
    worst = 0.0
    for b in BENCHMARKS:
        bm = load_benchmark(b, args.data_dir)
        for (E, name, pset), ref in bm.references.items():
            inst, st = bm.instances[name], get_setting(pset)
            feasible, _ = check_solution(ref.solution, inst, st, E)
            diff = abs(makespan(ref.solution, inst, st) - ref.optimum)
            worst = max(worst, diff)
            s = stats[(b, E, pset)]
            s[0] += 1
            s[1] += int(feasible)
            s[2] += int(diff <= 1e-5)
    print(f"{'benchmark':>9} {'E':>3} {'setting':>8} {'solutions':>10} {'feasible':>9} {'value reproduced':>17}")
    tot = [0, 0, 0]
    for (b, E, pset), (n, f, v) in sorted(stats.items()):
        print(f"{b:>9} {E:>3} {pset:>8} {n:>10} {f:>9} {v:>17}")
        tot = [tot[0] + n, tot[1] + f, tot[2] + v]
    print(f"{'TOTAL':>22} {tot[0]:>10} {tot[1]:>9} {tot[2]:>17}   (largest |difference| = {worst:.2e})")
    ok = tot[0] == tot[1] == tot[2] and tot[0] > 0
    print("VALIDATION " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
