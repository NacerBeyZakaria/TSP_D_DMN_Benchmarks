"""The nine problem settings of the DMN benchmark (Table 1 of the paper).

Flags (all verified against the 2,312 published reference solutions):
  sigma          launch and recovery times are 1 minute (False -> both are 0)
  launch_depot   the launch time is charged when the drone leaves the START depot
  loops          a drone may serve a customer and return to the SAME node ("loop")
  battery        the endurance limit E applies
  landing        the drone may land on the ground / wait outside the truck, so the
                 time spent waiting for the truck does NOT use the battery.
                 landing=False  -> the drone hovers: waiting uses the battery.

Note: the paper's running text and its Table 1 disagree on the launch time at the
depot for settings 7 and 8. The published solutions follow Table 1 (setting 7:
no launch time at the start depot, setting 8: launch time charged), which is
what is encoded here (see tests/dmn/test_reference_solutions.py).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class DMNSetting:
    pset: int
    sigma: bool
    launch_depot: bool
    loops: bool
    battery: bool
    landing: bool

    @property
    def sigma_L(self) -> float:
        return 1.0 if self.sigma else 0.0

    @property
    def sigma_R(self) -> float:
        return 1.0 if self.sigma else 0.0

    @property
    def name(self) -> str:
        return f"Pset{self.pset}"


_TABLE = {
    #     sigma launch_depot loops battery landing
    1: (True,  False, False, True,  True),
    2: (True,  False, False, True,  False),
    3: (True,  True,  False, True,  True),
    4: (True,  True,  False, True,  False),
    5: (False, True,  True,  True,  True),
    6: (False, True,  True,  True,  False),
    7: (True,  False, True,  True,  True),
    8: (True,  True,  True,  True,  False),
    9: (False, True,  True,  False, True),
}

SETTINGS = {p: DMNSetting(p, *flags) for p, flags in _TABLE.items()}
LOOP_FREE_PSETS = [p for p, s in SETTINGS.items() if not s.loops]       # 1-4
ALL_PSETS = sorted(SETTINGS)


def get_setting(pset: int) -> DMNSetting:
    try:
        return SETTINGS[int(pset)]
    except KeyError:
        raise ValueError(f"Unknown problem setting {pset}; expected 1..9")
