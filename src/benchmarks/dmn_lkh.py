"""LKH-based TSP-D heuristic: route first, cluster second (Agatz et al. scheme).

  Step 1 (route first)   a truck-only TSP tour through all customers, minimising the truck
                         driving time. With the LKH program (Lin-Kernighan-Helsgaun, Helsgaun
                         2000) when its executable is given (--lkh-path); otherwise an EXACT
                         tour by Held-Karp dynamic programming (instances have <= 10 customers,
                         where LKH essentially returns the optimal tour too). The tour source
                         is always recorded ("lkh" or "held-karp") - the result is never
                         labelled LKH when LKH was not used.
  Step 2 (cluster second) exact dynamic programming over the tour positions that chooses the
                         drone customers and their launch / rendezvous so that the makespan
                         of the DMN setting is minimal FOR THAT TOUR. A sortie (p, q, r) takes
                         the drone customer at position q (p < q < r); the truck follows the
                         tour from p to r skipping q; launch/recovery times, waiting and the
                         endurance rule of the setting are those of the shared evaluator.
                         Both orientations of the tour are tried.
  Loops (settings 5-9) are NOT used by this method: it returns loop-free solutions, which are
  feasible in every setting. This is a documented limitation of the method, not a bug.
The method is deterministic (the seed only matters for LKH).
"""
import itertools
import os
import shutil
import subprocess
import tempfile
from typing import List, Optional, Tuple

from .dmn_common import RunContext, RunResult
from .dmn_encoding import Problem, solution_to_chromosome
from .dmn_evaluator import simulate
from .dmn_feasibility import sortie_endurance_ok
from .dmn_solution import DMNSolution


# ----------------------------------------------------------------------
# Step 1: tours
# ----------------------------------------------------------------------

def tour_time(order: List[int], prob: Problem) -> float:
    T, END = prob.T, prob.end
    pi = [0] + list(order) + [END]
    return float(sum(T[pi[u], pi[u + 1]] for u in range(len(pi) - 1)))


def held_karp_tour(prob: Problem) -> List[int]:
    """Exact minimum-time truck tour 0 -> all customers -> end depot (n <= 14)."""
    cust, T, END = prob.customers, prob.T, prob.end
    n = len(cust)
    if n > 14:
        raise ValueError("Held-Karp fallback is limited to 14 customers; provide LKH")
    INF = float("inf")
    full = (1 << n) - 1
    dp = [[INF] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]
    for j in range(n):
        dp[1 << j][j] = T[0, cust[j]]
    for mask in range(1, 1 << n):
        for j in range(n):
            cur = dp[mask][j]
            if cur == INF or not (mask >> j) & 1:
                continue
            for k in range(n):
                if (mask >> k) & 1:
                    continue
                nm = mask | (1 << k)
                v = cur + T[cust[j], cust[k]]
                if v < dp[nm][k] - 1e-12:
                    dp[nm][k] = v
                    parent[nm][k] = j
    last = min(range(n), key=lambda j: dp[full][j] + T[cust[j], END])
    order, mask, j = [], full, last
    while j != -1:
        order.append(cust[j])
        pj = parent[mask][j]
        mask ^= 1 << j
        j = pj
    return order[::-1]


def lkh_tour(prob: Problem, lkh_path: str, seed: int = 1, time_limit: float = 1.0,
             scale: int = 1000) -> List[int]:
    """Truck tour computed by the LKH executable (TSPLIB FULL_MATRIX, integer times x scale).
    NOTE: this wrapper could not be exercised in the development environment (no LKH
    binary was available there); the Held-Karp fallback is what was tested."""
    cust, T, END = prob.customers, prob.T, prob.end
    nodes = [0] + cust
    n = len(nodes)
    C = [[0] * n for _ in range(n)]
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            u, v = nodes[a], nodes[b]
            t = T[u, END] if b == 0 else T[u, v]
            C[a][b] = int(round(scale * float(t)))
    symmetric = all(C[a][b] == C[b][a] for a in range(n) for b in range(n))
    with tempfile.TemporaryDirectory() as tmp:
        prob_f, par_f, tour_f = (os.path.join(tmp, x) for x in ("p.tsp", "p.par", "p.tour"))
        with open(prob_f, "w") as f:
            f.write(f"NAME : dmn\nTYPE : {'TSP' if symmetric else 'ATSP'}\nDIMENSION : {n}\n"
                    "EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\n"
                    "EDGE_WEIGHT_SECTION\n")
            for row in C:
                f.write(" ".join(map(str, row)) + "\n")
            f.write("EOF\n")
        with open(par_f, "w") as f:
            f.write(f"PROBLEM_FILE = {prob_f}\nOUTPUT_TOUR_FILE = {tour_f}\nRUNS = 1\n"
                    f"SEED = {int(seed)}\nTIME_LIMIT = {max(1, int(time_limit))}\n")
        subprocess.run([lkh_path, par_f], cwd=tmp, check=True, capture_output=True,
                       timeout=max(30, 10 * time_limit))
        ids, reading = [], False
        for line in open(tour_f):
            line = line.strip()
            if line.startswith("TOUR_SECTION"):
                reading = True
                continue
            if reading:
                v = int(line.split()[0])
                if v == -1:
                    break
                ids.append(v - 1)
    k = ids.index(0)
    ids = ids[k:] + ids[:k]
    return [nodes[i] for i in ids[1:]]


# ----------------------------------------------------------------------
# Step 2: exact split of a tour into truck and drone work
# ----------------------------------------------------------------------

def best_split(order: List[int], prob: Problem) -> Tuple[DMNSolution, float]:
    """Optimal choice of sorties for a FIXED visiting order (loop-free). Returns the solution
    and its makespan (equal to the shared evaluator's value; see tests)."""
    T, D, END = prob.T, prob.D, prob.end
    setting, E, elig = prob.setting, prob.E, prob.eligible
    sL, sR = setting.sigma_L, setting.sigma_R
    pi = [0] + list(order) + [END]
    m = len(pi)
    pref = [0.0] * m                              # pref[u] = truck time from pi[0] to pi[u]
    for u in range(1, m):
        pref[u] = pref[u - 1] + T[pi[u - 1], pi[u]]
    INF = float("inf")
    f = [INF] * m
    f[0] = 0.0
    how: List[Optional[Tuple[int, int]]] = [None] * m
    for r in range(1, m):
        f[r] = f[r - 1] + T[pi[r - 1], pi[r]]                      # plain truck move
        for p in range(0, r - 1):
            base = f[p] + (sL if (p > 0 or setting.launch_depot) else 0.0)
            path = pref[r] - pref[p]
            for q in range(p + 1, r):
                c = pi[q]
                if c not in elig:
                    continue
                seg = path - T[pi[q - 1], c] - T[c, pi[q + 1]] + T[pi[q - 1], pi[q + 1]]
                flight = D[pi[p], c] + D[c, pi[r]]
                if not sortie_endurance_ok(setting, E, flight, seg):
                    continue
                cand = base + max(seg, flight) + sR
                if cand < f[r] - 1e-12:
                    f[r], how[r] = cand, (p, q)
    sorties, drone_pos, r = [], set(), m - 1
    while r > 0:
        h = how[r]
        if h is None:
            r -= 1
        else:
            p, q = h
            sorties.append((pi[p], pi[q], pi[r]))
            drone_pos.add(q)
            r = p
    sorties.reverse()
    route = [0] + [pi[u] for u in range(1, m - 1) if u not in drone_pos] + [END]
    return DMNSolution(route, sorties), float(f[m - 1])


def run_lkh(prob: Problem, seed: int, time_limit: float, stop_value=None,
            max_evals=None, lkh_path: Optional[str] = None) -> RunResult:
    ctx = RunContext(prob, seed, time_limit, stop_value)
    source = "held-karp"
    if lkh_path:
        if not (os.path.isfile(lkh_path) or shutil.which(lkh_path)):
            raise FileNotFoundError(f"LKH executable not found: {lkh_path}")
        order = lkh_tour(prob, lkh_path, seed, time_limit)
        source = "lkh"
    else:
        order = held_karp_tour(prob)
    best_dp = float("inf")
    for orient in (order, order[::-1]):
        sol, dp_val = best_split(orient, prob)
        val = simulate(sol, prob.inst, prob.setting).makespan
        if abs(val - dp_val) > 1e-6:
            raise RuntimeError(f"DP value {dp_val} differs from the evaluator {val}")
        ctx.evaluate(solution_to_chromosome(sol, prob))
        best_dp = min(best_dp, dp_val)
    ctx.iterations = 1
    return ctx.result("LKH", tour_source=0 if source == "held-karp" else 1,
                      tour_time=tour_time(order, prob))
