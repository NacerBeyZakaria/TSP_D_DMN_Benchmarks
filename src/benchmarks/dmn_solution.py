"""Solution representation and the notation of the published reference solutions.

Node numbering follows the benchmark files: 0 = start depot, 1..n = customers,
n+1 = end depot (same physical place as 0).

A solution is
  route    : truck route [0, c1, ..., n+1] (an elementary path)
  sorties  : list of (launch, customer, rendezvous)
             launch != rendezvous -> normal sortie
             launch == rendezvous -> loop (drone returns to the node it left)
Reference notation:  "0 4 2 9 10 3 1 7 5 6 11 (0 8 7) (10 1 10)".
"""
import re
from dataclasses import dataclass, field
from typing import List, Tuple

Sortie = Tuple[int, int, int]


@dataclass
class DMNSolution:
    route: List[int]
    sorties: List[Sortie] = field(default_factory=list)

    @property
    def normal_sorties(self) -> List[Sortie]:
        return [s for s in self.sorties if s[0] != s[2]]

    @property
    def loops(self) -> List[Sortie]:
        return [s for s in self.sorties if s[0] == s[2]]

    def drone_customers(self) -> List[int]:
        return [s[1] for s in self.sorties]

    def copy(self) -> "DMNSolution":
        return DMNSolution(list(self.route), list(self.sorties))


_PAREN = re.compile(r"\(([^)]*)\)")


def parse_solution_string(text: str) -> DMNSolution:
    """Parse the notation of the reference solution files."""
    text = text.strip()
    if not text:
        raise ValueError("empty solution string")
    route = [int(x) for x in text.split("(")[0].split()]
    sorties = []
    for g in _PAREN.findall(text):
        parts = g.split()
        if len(parts) != 3:
            raise ValueError(f"bad sortie '{g}' in '{text}'")
        sorties.append(tuple(int(x) for x in parts))
    return DMNSolution(route, sorties)


def format_solution(sol: DMNSolution) -> str:
    s = " ".join(str(v) for v in sol.route)
    for i, j, k in sol.sorties:
        s += f" ({i} {j} {k})"
    return s
