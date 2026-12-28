"""The single makespan evaluator shared by every algorithm (and the validation tests).

Timing rules (validated: they reproduce the published optimal value of ALL 2,312
reference solutions, see tests/dmn/test_reference_solutions.py):

  * The truck drives along its route; arriving at a node it first RECOVERS a drone
    (waiting for the drone if the drone is later: the first arrived waits), which
    takes sigma_R; then performs any LOOPS hosted at the node (the truck waits for
    each loop: launch + flight out + flight back + recovery); then LAUNCHES a
    normal sortie (sigma_L; not charged at the start depot unless launch_depot).
  * A normal sortie (i, j, k): the drone leaves i right after the launch, flies
    i -> j -> k, and the truck drives i ... k along its route.
  * Loops at the end depot are always charged the launch time, and their outbound
    leg uses the START depot row of tauD (the end-depot row of the files is 0).
  * Makespan = time at which the truck is at the end depot (everything done).
"""
from dataclasses import dataclass
from typing import List, Optional

from .dmn_settings import DMNSetting
from .dmn_solution import DMNSolution


@dataclass
class SortieRecord:
    kind: str                       # "n" normal sortie, "l" loop
    launch: int
    customer: int
    rendezvous: int
    flight: float                   # drone flight time (out + back)
    duration: Optional[float]       # launch completed -> recovery completed (normal only)


@dataclass
class EvalResult:
    makespan: float
    records: List[SortieRecord]


def simulate(sol: DMNSolution, inst, setting: DMNSetting) -> EvalResult:
    """Return the makespan and one record per sortie. The solution is assumed
    structurally valid (use dmn_feasibility.check_solution first for external input)."""
    T, D, end = inst.tauT, inst.tauD, inst.end
    sL, sR = setting.sigma_L, setting.sigma_R
    route = sol.route

    launch_at, recover_at, loops_at = {}, {}, {}
    for i, j, k in sol.sorties:
        if i == k:
            loops_at.setdefault(i, []).append(j)
        else:
            launch_at[i] = (j, k)
            recover_at[k] = (i, j)

    t = 0.0
    drone_arrival = {}              # rendezvous node -> time the drone gets there
    launched_at = {}                # launch node -> time the launch was completed
    records: List[SortieRecord] = []

    prev = route[0]
    for idx, node in enumerate(route):
        if idx > 0:
            t += T[prev, node]
            if node in recover_at:
                i, j = recover_at[node]
                t = max(t, drone_arrival[node]) + sR
                records.append(SortieRecord("n", i, j, node, D[i, j] + D[j, node],
                                            t - launched_at[i]))
        for j in loops_at.get(node, ()):
            out = D[0, j] if node == end else D[node, j]
            charge_launch = (node != 0) or setting.launch_depot
            t += (sL if charge_launch else 0.0) + out + D[j, node] + sR
            records.append(SortieRecord("l", node, j, node, out + D[j, node], None))
        if node in launch_at:
            charge_launch = (node != 0) or setting.launch_depot
            t += sL if charge_launch else 0.0
            launched_at[node] = t
            j, k = launch_at[node]
            drone_arrival[k] = t + D[node, j] + D[j, k]
        prev = node
    return EvalResult(float(t), records)


def makespan(sol: DMNSolution, inst, setting: DMNSetting) -> float:
    return simulate(sol, inst, setting).makespan
