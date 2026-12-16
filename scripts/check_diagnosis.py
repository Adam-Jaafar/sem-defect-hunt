"""How often does the decision module name the right reason for a poor picture? Offline.

    python scripts/check_diagnosis.py [cases per kind] [first seed]

The stand-in scene knows the truth. Each case is one check at the border of the wires (6 small pictures), repeated under conditions that
could mislead it. What matters most is the last column: pictures with more than 0.2 um blur radius, or without any pattern, called sharp.
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from decision_scene import WireScene  # noqa: E402
from sem_defect_hunt.decision_agent import BudgetedSession, DecisionAgent  # noqa: E402
from sem_defect_hunt.decision_checks import BLUR_PER_UM  # noqa: E402

LIMIT = 0.18
KINDS = ("sharp", "defocus", "astigmatism", "no_signal")
NAMES = KINDS + ("exposure", "changed", "unknown")


class Scene(WireScene):
    blank, stress, shots = False, "clean", 0

    def pattern(self, x, y, px):
        return 0.4 + 0 * x * y if self.blank else super().pattern(x, y, px)

    def acquire(self):
        f, ro = super().acquire()
        self.shots += 1
        a = f.astype(float)
        if self.stress == "brightness drifts 10 %":
            a *= 1 - 0.02 * self.shots
        elif self.stress == "dark square after the first picture" and self.shots > 1:
            h, w = a.shape
            a[3 * h // 8:5 * h // 8, 3 * w // 8:5 * w // 8] *= 0.45
        elif self.stress == "picture moves 6 px per shot":
            a = np.roll(a, 6 * self.shots, 1)
        elif self.stress == "far too bright":
            a += 60000
        return np.clip(a, 0, 65535).astype(np.uint16), ro


STRESSES = ("clean", "noise x 4", "sample turned", "parallel wires only", "brightness drifts 10 %", "picture moves 6 px per shot",
            "dark square after the first picture", "far too bright")


def one(job):
    stress, kind, seed = job
    r = np.random.default_rng([seed, KINDS.index(kind)])
    while True:                                                  # within 0.02 um of the limit both names are acceptable: draw again
        focus, split, diagonal = r.uniform(-40, 40), r.uniform(-30, 30), r.uniform(-30, 30)
        if kind == "defocus":
            focus = r.choice([-1, 1]) * r.uniform(40, 150)
        elif kind == "astigmatism":
            focus, split, diagonal = r.uniform(-120, 120), r.uniform(-90, 90), r.uniform(-90, 90)
        rest, blur = BLUR_PER_UM * np.hypot(split, diagonal), BLUR_PER_UM * np.sqrt(focus**2 + split**2 + diagonal**2)
        true = "astigmatism" if rest > LIMIT else "defocus" if blur > LIMIT else "sharp"
        if kind == "no_signal" or (true == kind and min(abs(rest - LIMIT), abs(blur - LIMIT)) > 0.02):
            break
    s = Scene(seed, None, split=split, diagonal=diagonal, unit_um=r.choice([250.0, 400.0, 800.0]), focus_error=0.0,
              noise=0.2 if stress == "noise x 4" else 0.05, angle=r.uniform(-np.pi / 4, np.pi / 4) if stress == "sample turned" else 0.0)
    s.stress, s.blank = stress, kind == "no_signal"
    s.c["focus"] += focus * 1e-6
    a = DecisionAgent(align_at=(0.0 if stress == "parallel wires only" else s.EDGE, 0.0), max_blur_um=LIMIT)
    a._check_optics(BudgetedSession(s, 600, 150))
    got = a._diagnosis()
    return got, got == "sharp" and (s.blank or blur > 0.2)


def main(runs=60, first=0):
    with ProcessPoolExecutor() as pool:
        for stress in STRESSES:
            print(f"\n{stress:36s}" + "".join(f"{n:>12s}" for n in NAMES) + "   wrongly sharp")
            for kind in KINDS:
                out = list(pool.map(one, [(stress, kind, first + i) for i in range(runs)]))
                got = Counter(q[0] for q in out)
                print(f"  truth: {kind:27s}" + "".join(f"{got[n] or '':>12}" for n in NAMES) + f"{sum(q[1] for q in out):16d}", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
