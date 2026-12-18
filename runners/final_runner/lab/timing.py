"""Model of the wall-clock time t that the server charges.

Official scoring uses wall time since the run started, minus the time the
server waited for its engine page. Our own computation and network round trips
therefore count. The numbers below are placeholders until the sandbox
calibration (lab/live/calibrate.py) replaces them via ``--time-model``.

Open question the calibration must settle: whether frame rendering and
``wait`` are "engine time" (then subtracted and nearly free) or not. The
defaults are pessimistic: frame time is charged.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

FULL_PIXELS = 1024 * 768


@dataclass(frozen=True)
class TimeModel:
    rtt_s: float = 0.10  # one HTTPS request/response, any endpoint
    acquire_overhead_s: float = 0.15  # per-frame server overhead beyond pixel dwell
    download_full_s: float = 0.30  # transfer of one full 1024x768 16-bit frame
    charge_frame_time: bool = True  # pixel dwell x pixels counts toward t
    charge_wait: bool = True  # simulated wait seconds count toward t
    compute_scale: float = 1.0  # multiplier on measured host compute time
    frame_overhead_full_s: float = 0.0  # scan overhead per full 1024x768 frame, proportional to pixels
    source: str = "uncalibrated defaults"

    def set_cost(self) -> float:
        return self.rtt_s

    def read_cost(self) -> float:
        return self.rtt_s

    def acquire_cost(self, width: int, height: int, dwell_s: float) -> float:
        pixels = width * height
        frame = pixels * dwell_s + self.frame_overhead_full_s * pixels / FULL_PIXELS if self.charge_frame_time else 0.0
        return self.rtt_s + self.acquire_overhead_s + frame + self.download_full_s * pixels / FULL_PIXELS

    def wait_cost(self, seconds: float) -> float:
        return self.rtt_s + (seconds if self.charge_wait else 0.0)

    @classmethod
    def load(cls, path: str | Path | None) -> "TimeModel":
        if not path:
            return cls()
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)
