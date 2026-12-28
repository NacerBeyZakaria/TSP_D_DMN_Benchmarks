"""Chromosome encoding / decoding shared by GA, TS, the hybrid and ALNS.

A chromosome = (perm, assign)
  perm   : permutation of all customers 1..n (visiting order)
  assign : list indexed by customer id (length n+2)
             0   -> served by the truck
             s>=1-> served by the drone on a NORMAL sortie that spans s truck edges:
                    launched at the last truck node before the customer in perm,
                    recovered at the s-th truck node that follows (the end depot if the
                    route ends first). The truck keeps serving customers meanwhile.
             -1  -> served by the drone on a LOOP hosted at the last truck node before
                    the customer in perm (at the END depot if there is none yet).
             -2  -> served by the drone on a LOOP hosted at the END depot, wherever the
                    customer stands in perm (loops at the depot are performed when the
                    truck arrives there). Loop values only for settings 5-9.

Decoding scans perm once and builds a feasible DMNSolution. Repairs are COUNTED, never
silent, and written back into the chromosome (Lamarckian repair):
  overlap repair   : a drone customer met while another sortie is open (one drone) is
                     served by the truck.
  endurance repair : a normal sortie tries its span, then shorter spans; if none respects
                     the endurance of the setting, the customer is served by the truck.
                     A loop that violates the endurance is served by the truck.
Every decoded solution is verified (structure + endurance) by the evaluation functions;
a failure raises RuntimeError (it would be a bug, never a silent event).
"""
from dataclasses import dataclass
from typing import List, Tuple

from .dmn_feasibility import check_endurance, check_structure, sortie_endurance_ok
from .dmn_evaluator import simulate
from .dmn_settings import DMNSetting
from .dmn_solution import DMNSolution


class Problem:
    """Instance + setting + endurance, with precomputed fields (one per run)."""

    def __init__(self, inst, setting: DMNSetting, E: float):
        self.inst = inst
        self.setting = setting
        self.E = float(E)
        self.n = inst.n
        self.end = inst.end
        self.eligible = set(inst.eligible)
        self.eligible_list = sorted(inst.eligible)
        self.customers = inst.customers
        self.max_span = inst.n + 1          # published optima use spans up to n
        self.allow_loops = setting.loops
        self.T = inst.tauT
        self.D = inst.tauD

    def assign_values(self) -> List[int]:
        vals = list(range(0, self.max_span + 1))
        if self.allow_loops:
            vals += [-1, -2]
        return vals


@dataclass
class Chromosome:
    perm: List[int]
    assign: List[int]
    fitness: float = float("inf")

    def copy(self) -> "Chromosome":
        return Chromosome(list(self.perm), list(self.assign), self.fitness)

    def signature(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        return tuple(self.perm), tuple(self.assign)


@dataclass
class DecodeStats:
    overlap_repairs: int = 0
    endurance_repairs: int = 0

    @property
    def total(self) -> int:
        return self.overlap_repairs + self.endurance_repairs


def decode(chrom: Chromosome, prob: Problem) -> Tuple[DMNSolution, DecodeStats]:
    """Chromosome -> feasible solution (+ counted repairs, written back)."""
    T, D, END = prob.T, prob.D, prob.end
    setting, E, elig = prob.setting, prob.E, prob.eligible
    assign = chrom.assign
    route = [0]
    sorties: List[Tuple[int, int, int]] = []
    stats = DecodeStats()
    pending = None

    def close(p):
        nodes = p["nodes"]
        li = p["insert_at"] - 1                      # index of the launch node in route
        c, a = p["customer"], p["launch"]
        for s in range(min(p["span"], len(nodes)), 0, -1):
            ri = p["insert_at"] + s - 1
            seg = sum(T[route[u], route[u + 1]] for u in range(li, ri))
            flight = D[a, c] + D[c, nodes[s - 1]]
            if sortie_endurance_ok(setting, E, flight, seg):
                sorties.append((a, c, nodes[s - 1]))
                assign[c] = s
                return
        route.insert(p["insert_at"], c)              # served by the truck instead
        assign[c] = 0
        stats.endurance_repairs += 1

    for c in chrom.perm:
        a = assign[c] if c in elig else 0
        if a < 0 and not prob.allow_loops:
            a = 0
        if a == -2:                                  # loop at the end depot
            if sortie_endurance_ok(setting, E, D[0, c] + D[c, END], None, loop=True):
                sorties.append((END, c, END))
                continue
            stats.endurance_repairs += 1
            a = 0
        elif a == -1:
            if pending is not None:
                stats.overlap_repairs += 1
                a = 0
            else:
                host = route[-1] if route[-1] != 0 else END
                out = D[0, c] if host == END else D[host, c]
                if sortie_endurance_ok(setting, E, out + D[c, host], None, loop=True):
                    sorties.append((host, c, host))
                    continue
                stats.endurance_repairs += 1
                a = 0
        elif a >= 1:
            if pending is None:
                pending = {"customer": c, "launch": route[-1], "span": a,
                           "insert_at": len(route), "nodes": []}
                continue
            stats.overlap_repairs += 1
            a = 0
        assign[c] = 0
        route.append(c)
        if pending is not None:
            pending["nodes"].append(c)
            if len(pending["nodes"]) == pending["span"]:
                close(pending)
                pending = None

    route.append(END)
    if pending is not None:                          # the route ended first: rdv = end depot
        pending["nodes"].append(END)
        close(pending)

    return DMNSolution(route, sorties), stats


def evaluate_chromosome(chrom: Chromosome, prob: Problem):
    """Decode, verify and evaluate. Returns (solution, makespan, DecodeStats).
    Sets chrom.fitness. Raises RuntimeError if the decoder ever produced an infeasible
    solution (this cannot happen unless there is a bug)."""
    sol, stats = decode(chrom, prob)
    ok, msg = check_structure(sol, prob.inst, prob.setting)
    res = simulate(sol, prob.inst, prob.setting) if ok else None
    if ok:
        ok, msg = check_endurance(res.records, prob.setting, prob.E)
    if not ok:
        raise RuntimeError(f"decoder produced an infeasible solution: {msg}")
    chrom.fitness = res.makespan
    return sol, res.makespan, stats


def solution_to_chromosome(sol: DMNSolution, prob: Problem) -> Chromosome:
    """Encode ANY feasible solution (long sorties and loops included)."""
    route, END = sol.route, prob.end
    pos = {v: i for i, v in enumerate(route)}
    launch_c = {i: (j, pos[k] - pos[i]) for i, j, k in sol.normal_sorties}
    loops_at = {}
    for i, j, _ in sol.loops:
        loops_at.setdefault(i, []).append(j)
    perm, assign = [], [0] * (prob.n + 2)
    for j in loops_at.get(END, []):          # end-depot loops: dedicated gene value
        perm.append(j)
        assign[j] = -2
    for node in route[:-1]:
        if node != 0:
            perm.append(node)
            for j in loops_at.get(node, []):
                perm.append(j)
                assign[j] = -1
        if node in launch_c:
            j, span = launch_c[node]
            perm.append(j)
            assign[j] = span
    return Chromosome(perm, assign)


def truck_only_chromosome(route_customers: List[int], prob: Problem) -> Chromosome:
    return Chromosome(list(route_customers), [0] * (prob.n + 2))
