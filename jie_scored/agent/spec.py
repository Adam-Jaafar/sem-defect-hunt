"""What a task asks for, in numbers. Written once per task BEFORE the clock starts (from the brief)."""
from dataclasses import dataclass


@dataclass
class TaskSpec:
    kind: str = 'locate'                 # locate | measure
    defect: str = 'particle'             # particle | break
    size: tuple = (4e-6, 9e-6)           # accepted size range of the defect [m]
    detector: str = 'bse'
    survey_mag: float = 100.0
    verify_mag: float = 1500.0
    t_ref: float = 300.0                 # time constant of the score [s]
    time_budget: float = 600.0           # [s]
    half_range: float = 600e-6           # stage range [m]


@dataclass
class Candidate:
    x: float                             # stage position that centres it [m]
    y: float
    size: float                          # [m]
    p: float                             # belief that this is the target, 0..1
    verified: bool = False
    why: str = ''
