"""Feasibility rules of a DMN setting: structure, eligibility, one drone, endurance."""
from typing import List, Optional, Tuple

from .dmn_evaluator import SortieRecord, makespan, simulate
from .dmn_settings import DMNSetting
from .dmn_solution import DMNSolution

EPS = 1e-9


def sortie_endurance_ok(setting: DMNSetting, E: float, flight: float,
                        truck_segment: Optional[float] = None,
                        loop: bool = False) -> bool:
    """Endurance of ONE sortie.

    landing allowed (settings 1,3,5,7): flight + sigma_R <= E (waiting is free).
    no landing (2,4,6,8): the drone hovers while waiting, so the time from the end of
        the launch to the end of the recovery counts:
        max(truck_segment, flight) + sigma_R <= E   (truck_segment = truck driving
        time between launch and rendezvous nodes).
    loops: flight + sigma_R <= E.  setting 9: no battery limit.
    """
    if not setting.battery:
        return True
    sR = setting.sigma_R
    if loop or setting.landing or truck_segment is None:
        return flight + sR <= E + EPS
    return max(truck_segment, flight) + sR <= E + EPS


def check_structure(sol: DMNSolution, inst, setting: DMNSetting) -> Tuple[bool, str]:
    n, end = inst.n, inst.end
    route = sol.route
    if len(route) < 2 or route[0] != 0 or route[-1] != end:
        return False, "route must start at node 0 and end at node n+1"
    if len(set(route)) != len(route):
        return False, "route is not an elementary path"
    if any(v < 0 or v > end for v in route) or any(v in (0, end) for v in route[1:-1]):
        return False, "invalid node in route"
    pos = {v: i for i, v in enumerate(route)}
    eligible = set(inst.eligible)
    drone = []
    for s in sol.sorties:
        if len(s) != 3:
            return False, "a sortie must be (launch, customer, rendezvous)"
        i, j, k = s
        if not (1 <= j <= n):
            return False, f"sortie {s}: invalid customer"
        if j not in eligible:
            return False, f"customer {j} is not drone-eligible"
        if j in pos:
            return False, f"customer {j} served by both truck and drone"
        if i not in pos or k not in pos:
            return False, f"sortie {s}: launch / rendezvous not on the truck route"
        if i == k:
            if not setting.loops:
                return False, f"loops are not allowed in setting {setting.pset}"
            if i == 0:
                return False, "loops are not allowed at the start depot"
        else:
            if i == end or k == 0:
                return False, f"sortie {s}: cannot launch at the end depot / recover at the start depot"
            if pos[i] >= pos[k]:
                return False, f"sortie {s}: rendezvous must come after the launch"
        drone.append(j)
    if len(drone) != len(set(drone)):
        return False, "a customer is served by two sorties"
    if set(pos) - {0, end} | set(drone) != set(inst.customers):
        missing = set(inst.customers) - (set(pos) | set(drone))
        return False, f"unserved customers: {sorted(missing)}"
    spans = sorted((pos[i], pos[k]) for i, _, k in sol.normal_sorties)
    for a in range(len(spans) - 1):
        if spans[a][1] > spans[a + 1][0]:
            return False, "normal sorties overlap (one drone only)"
    for i, _, _ in sol.loops:                       # no loop while the drone is away
        if any(a < pos[i] < b for a, b in spans):
            return False, "a loop is performed while the drone is on another sortie"
    return True, "structure ok"


def check_endurance(records: List[SortieRecord], setting: DMNSetting, E: float
                    ) -> Tuple[bool, str]:
    if not setting.battery:
        return True, "no battery limit"
    sR = setting.sigma_R
    for r in records:
        if r.kind == "l" or setting.landing:
            used = r.flight + sR
        else:
            used = r.duration
        if used > E + EPS:
            return False, (f"sortie ({r.launch},{r.customer},{r.rendezvous}) uses "
                           f"{used:.4f} > E={E}")
    return True, "endurance ok"


def check_solution(sol: DMNSolution, inst, setting: DMNSetting, E: float
                   ) -> Tuple[bool, str]:
    ok, msg = check_structure(sol, inst, setting)
    if not ok:
        return False, msg
    return check_endurance(simulate(sol, inst, setting).records, setting, E)


def evaluate_checked(sol: DMNSolution, inst, setting: DMNSetting, E: float) -> float:
    """Makespan of a solution (one simulation); raises ValueError if infeasible."""
    ok, msg = check_structure(sol, inst, setting)
    if not ok:
        raise ValueError(f"infeasible solution: {msg}")
    res = simulate(sol, inst, setting)
    ok, msg = check_endurance(res.records, setting, E)
    if not ok:
        raise ValueError(f"infeasible solution: {msg}")
    return res.makespan
