"""Runs the decision module with anybody's calibrator, search order and detector (owner: Jie).

It never submits. The result is a proposal that a person or a separate script may send:

    agent = DecisionAgent(calibrator=DirectionalSplitCalibrator(), detector=VoidAndDefectDetector())
    found = agent.find(session, tiles=[(x, y), ...], search_mag=2000, zoom_mag=4000)
    print(found.x_m, found.y_m, found.sure)

Every part only needs the interface that is already in the shared files:
    calibrator.align_column(session, init_readouts) -> object with focus_m, stig_x, stig_y        (ColumnCalibrator and its replacements)
    detector.detect(frame, mag=, srot_rad=) -> (candidate, map), candidate has snr, delta_stage_x_m, delta_stage_y_m
    tiles: stage positions in visiting order, for example from CoarseExplorer.generate_spiral_waypoints()
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from .agent import _image_rotation
from .alignment import ColumnCalibrator
from .decision import Policy
from .detector import DefectDetector
from .kinematics import clamp_stage, hfw_from_mag, safe_wd_guard


@dataclass
class Found:
    """A proposal. sure is True only when the last look at high magnification confirmed the defect."""

    x_m: float | None
    y_m: float | None
    sure: bool
    chance: float
    seconds: float
    actions: int
    trace: list = field(default_factory=list)


class CountedSession:
    """Passes everything on and counts the control changes, for sessions whose state() does not report them."""

    def __init__(self, session: Any) -> None:
        self._s, self._n, self._t0 = session, 0, time.monotonic()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)

    def set(self, **controls: Any) -> Any:
        self._n += 1
        return self._s.set(**controls)

    def act(self, *a: Any, **k: Any) -> Any:
        self._n += 1
        return self._s.act(*a, **k)

    def used(self) -> tuple[float, int]:
        """(seconds, actions) as the server counts them, else our own count."""
        state = getattr(self._s, "state", None)
        run = (state() or {}).get("run") if callable(state) else None
        run = run or {}
        seconds, actions = run.get("time_used"), run.get("actions_used")
        return (time.monotonic() - self._t0 if seconds is None else float(seconds),
                self._n if actions is None else int(actions))


class DecisionAgent:
    def __init__(
        self,
        calibrator: Any = None,
        detector: Any = None,
        confirm_snr: float = 8.0,
        typical_snr: float = 15.0,
        align_at: tuple[float, float] | None = None,
    ) -> None:
        self.calibrator = calibrator or ColumnCalibrator()
        self.detector = detector or DefectDetector()
        self.confirm_snr = confirm_snr      # both depend on the detector's scale and have to be set with practice runs
        self.typical_snr = typical_snr
        self.align_at = align_at            # a place with edges in BOTH directions, never the defect: scanning darkens it

    def _align(self, s: CountedSession, mag: float) -> None:
        here = s.readouts()["stage"]
        if self.align_at is not None:
            s.set(stageX=self.align_at[0], stageY=self.align_at[1], mag=mag)
        # The server's readouts() has no contrast, brightness, stigX or stigY; without the controls a calibrator starts from defaults.
        r = self.calibrator.align_column(s, init_readouts={**s.readouts(), **s.get()})
        back = dict(stageX=here["x"], stageY=here["y"]) if self.align_at is not None else {}
        s.set(focus=safe_wd_guard(r.focus_m), stigX=r.stig_x, stigY=r.stig_y, **back)

    def _look(self, s: CountedSession, x: float, y: float, mag: float) -> tuple[float, float, float]:
        s.set(stageX=x, stageY=y, mag=mag, res="1024x768", dwell=1e-6, reduced=False)
        frame, ro = s.acquire()
        c, _ = self.detector.detect(frame, mag=mag, srot_rad=_image_rotation(s, ro))
        return (*clamp_stage(x + c.delta_stage_x_m, y + c.delta_stage_y_m), float(c.snr))

    def find(self, session: Any, tiles: list[tuple[float, float]], search_mag: float, zoom_mag: float,
             seconds: float = 600.0, actions: int = 150, align_actions: int = 60) -> Found:
        """Look, zoom, realign and stop as the policy says. align_actions: the most that one alignment uses."""
        s, log = CountedSession(session), []
        self._align(s, search_mag)
        p = Policy(list(tiles), seconds=seconds, actions=actions, typical=self.typical_snr, focus_n=align_actions,
                   zoom_focused=True)
        while True:
            t, n = s.used()
            a = p.next(t, actions - n)
            log.append(dict(do=a.do, why=a.why, seconds=round(t, 1), actions=n))
            if a.do == "look":
                x, y, snr = self._look(s, *a.tile, search_mag)
                log[-1].update(tile=a.tile, snr=snr)
                p.saw(a.tile, [(x, y, snr)])
            elif a.do == "zoom":
                h = a.hit
                x, y, snr = self._look(s, h.x, h.y, zoom_mag)
                near = math.hypot(x - h.x, y - h.y) < max(1.5e-6, 0.1 * hfw_from_mag(zoom_mag))
                verdict = "no" if not near or snr < 0.5 * self.confirm_snr else "yes" if snr >= self.confirm_snr else "unclear"
                log[-1].update(snr=snr, verdict=verdict)
                p.checked(h, verdict, x, y)
            elif a.do == "refocus":
                self._align(s, search_mag)
                p.refocused()
            else:
                h = a.hit
                return Found(h.x if h else None, h.y if h else None, a.sure, a.chance, t, n, log)
