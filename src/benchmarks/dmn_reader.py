"""Reader for the four official DMN archives (read directly from the ZIP files).

Expected files in <data_dir> (default data/dmn):
  *DMN-B1.zip, *DMN-B2.zip                 instances (one folder per instance with
                                            tauT.csv, tauD.csv and, for B1, Cprime.csv)
  *DMN-B1-solutions.zip, *DMN-B2-solutions.zip
                                            DMN-Bx-20-solutions.csv, DMN-Bx-40-solutions.csv

Facts verified on the archives (see tests/dmn/test_reader.py):
  B1: 36 instances, 10 customers, matrices 12x12, Cprime = drone-eligible customers
  B2: 100 instances (P0..P99), 9 customers, matrices 11x11, every customer eligible
  Node 0 / node n+1 are the start / end depot. Row n+1 of both matrices is all zero
  (nothing leaves the end depot); arcs INTO the end depot are column n+1.
  The endurance E (20 or 40) is NOT in the instance: it is the name of the solution
  file. Launch and recovery times are 1 minute (setting dependent, see dmn_settings).
"""
import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dmn_solution import DMNSolution, parse_solution_string

DEFAULT_DATA_DIR = Path("data") / "dmn"
BENCHMARKS = ("B1", "B2")


@dataclass
class DMNInstance:
    benchmark: str
    name: str
    family: str
    n: int                   # number of customers
    tauT: np.ndarray         # (n+2, n+2) truck travel times (minutes)
    tauD: np.ndarray         # (n+2, n+2) drone travel times (minutes)
    eligible: List[int]      # drone-eligible customers

    @property
    def end(self) -> int:
        return self.n + 1

    @property
    def customers(self) -> List[int]:
        return list(range(1, self.n + 1))


@dataclass
class DMNReference:
    benchmark: str
    endurance: int
    instance: str
    pset: int
    optimum: float
    solution: DMNSolution


def _family(benchmark: str, name: str) -> str:
    if benchmark == "B1":
        m = re.search(r"T1234(\d\d)v\d+", name)
        return f"B1-{m.group(1)}" if m else "B1"
    return "B2"


def _find_zip(data_dir: Path, benchmark: str, solutions: bool) -> Path:
    suffix = f"DMN-{benchmark}-solutions.zip" if solutions else f"DMN-{benchmark}.zip"
    hits = sorted(p for p in Path(data_dir).glob(f"*{suffix}") if p.is_file())
    if not hits:
        raise FileNotFoundError(
            f"No '*{suffix}' found in {Path(data_dir).resolve()}. Copy the four "
            f"official DMN zip files into that folder.")
    return hits[0]


def _loadtxt(raw: bytes) -> np.ndarray:
    return np.loadtxt(io.StringIO(raw.decode("utf-8-sig")), delimiter=",", ndmin=2)


def _read_instances(zip_path: Path, benchmark: str) -> Dict[str, DMNInstance]:
    out: Dict[str, DMNInstance] = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        folders = sorted({n.rsplit("/", 1)[0] for n in names if n.endswith("/tauT.csv")})
        for folder in folders:
            inst = folder.rsplit("/", 1)[-1]
            T = _loadtxt(z.read(f"{folder}/tauT.csv"))
            D = _loadtxt(z.read(f"{folder}/tauD.csv"))
            if T.shape != D.shape or T.shape[0] != T.shape[1]:
                raise ValueError(f"{inst}: inconsistent matrices {T.shape} / {D.shape}")
            n = T.shape[0] - 2
            cfile = f"{folder}/Cprime.csv"
            if cfile in names:
                txt = z.read(cfile).decode("utf-8-sig").replace("\n", ",")
                elig = sorted(int(float(x)) for x in txt.split(",") if x.strip())
            else:
                elig = list(range(1, n + 1))
            if not set(elig) <= set(range(1, n + 1)):
                raise ValueError(f"{inst}: eligible customers out of range: {elig}")
            out[inst] = DMNInstance(benchmark, inst, _family(benchmark, inst),
                                    n, T, D, elig)
    return out


def _read_references(zip_path: Path, benchmark: str
                     ) -> Dict[Tuple[int, str, int], DMNReference]:
    refs: Dict[Tuple[int, str, int], DMNReference] = {}
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            m = re.search(rf"DMN-{benchmark}-(\d+)-solutions\.csv$", member)
            if not m:
                continue
            E = int(m.group(1))
            text = z.read(member).decode("utf-8-sig")
            rows = list(csv.reader(io.StringIO(text)))
            hdr = rows[0]
            cols = {}
            for idx, h in enumerate(hdr):
                mm = re.match(r"Pset(\d)-opt$", h.strip())
                if mm:
                    cols[int(mm.group(1))] = idx
            for r in rows[1:]:
                if not r or not r[0].strip():
                    continue
                for p, c in cols.items():
                    refs[(E, r[0].strip(), p)] = DMNReference(
                        benchmark, E, r[0].strip(), p, float(r[c]),
                        parse_solution_string(r[c + 1]))
    return refs


class DMNBenchmark:
    """One benchmark (B1 or B2): instances + published reference solutions."""

    def __init__(self, benchmark: str, data_dir=DEFAULT_DATA_DIR):
        if benchmark not in BENCHMARKS:
            raise ValueError(f"benchmark must be one of {BENCHMARKS}")
        self.benchmark = benchmark
        self.data_dir = Path(data_dir)
        self.instances = _read_instances(_find_zip(self.data_dir, benchmark, False), benchmark)
        self.references = _read_references(_find_zip(self.data_dir, benchmark, True), benchmark)
        missing = {k[1] for k in self.references} - set(self.instances)
        if missing:
            raise ValueError(f"reference solutions without instance: {sorted(missing)[:3]}")

    def names(self) -> List[str]:
        return sorted(self.instances)

    def endurances(self) -> List[int]:
        return sorted({k[0] for k in self.references})

    def psets(self, endurance: int) -> List[int]:
        return sorted({k[2] for k in self.references if k[0] == endurance})

    def reference(self, endurance: int, name: str, pset: int) -> Optional[DMNReference]:
        return self.references.get((endurance, name, pset))


_CACHE: Dict[Tuple[str, str], DMNBenchmark] = {}


def load_benchmark(benchmark: str, data_dir=DEFAULT_DATA_DIR) -> DMNBenchmark:
    key = (benchmark, str(Path(data_dir).resolve()))
    if key not in _CACHE:
        _CACHE[key] = DMNBenchmark(benchmark, data_dir)
    return _CACHE[key]
