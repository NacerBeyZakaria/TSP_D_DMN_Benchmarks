import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA_DIR = os.path.join(ROOT, "data", "dmn")

import numpy as np                                    # noqa: E402
from benchmarks.dmn_reader import DMNInstance          # noqa: E402


def tiny_instance(T=None, D=None, n=3, eligible=(3,)):
    """5-node toy instance (depot 0, customers 1..3, end depot 4); unused arcs cost 99."""
    size = n + 2
    TT, DD = np.full((size, size), 99.0), np.full((size, size), 99.0)
    for M in (TT, DD):
        np.fill_diagonal(M, 0.0)
    for (i, j), v in (T or {}).items():
        TT[i, j] = v
    for (i, j), v in (D or {}).items():
        DD[i, j] = v
    DD[size - 1, :] = 0.0                              # like the files: nothing leaves the end depot
    TT[size - 1, :] = 0.0
    return DMNInstance("TOY", "toy", "toy", n, TT, DD, list(eligible))
