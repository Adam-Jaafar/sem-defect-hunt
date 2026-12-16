"""How often does the decision module name the right reason for a poor picture? Offline.

    python scripts/check_diagnosis.py [cases per kind] [first seed]

The stand-in scene knows the truth. Each case: one check at the border of the wires (at most 5 small pictures), then the name that
diagnose() gives. "sharp" together with no hit means: the target is not in this region, go on.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from decision_scene import WireScene  # noqa: E402
from sem_defect_hunt.decision_agent import BudgetedSession, DecisionAgent  # noqa: E402
from sem_defect_hunt.decision_checks import BLUR_PER_UM  # noqa: E402

LIMIT = 0.18


class Blank(WireScene):
    def pattern(self, x, y, px):
        return 0.4 + 0 * x * y


def case(kind, r, seed):
    """(scene, expected name). Cases within 0.02 um of the limit are drawn again: there both names are acceptable."""
    while True:
        focus, split, diagonal = r.uniform(-40, 40), r.uniform(-30, 30), r.uniform(-30, 30)
        if kind == "defocus":
            focus = r.choice([-1, 1]) * r.uniform(40, 150)
        elif kind == "astigmatism":
            split, diagonal = r.uniform(-90, 90), r.uniform(-90, 90)
        rest, blur = BLUR_PER_UM * np.hypot(split, diagonal), BLUR_PER_UM * np.sqrt(focus**2 + split**2 + diagonal**2)
        true = "astigmatism" if rest > LIMIT else "defocus" if blur > LIMIT else "sharp"
        if kind == "no_signal" or (true == kind and min(abs(rest - LIMIT), abs(blur - LIMIT)) > 0.02):
            break
    s = (Blank if kind == "no_signal" else WireScene)(seed, None, split=split, diagonal=diagonal, unit_um=r.choice([250.0, 400.0, 800.0]),
                                                      focus_error=0.0)
    s.c["focus"] += focus * 1e-6
    return s


def main(runs=60, first=0):
    names = ("sharp", "defocus", "astigmatism", "no_signal", "unknown")
    print(f"{'truth':14s}" + "".join(f"{n:>13s}" for n in names) + "    actions, mean")
    for kind in names[:4]:
        r, got, n = np.random.default_rng(first + 77), Counter(), []
        for i in range(runs):
            s = case(kind, r, first + i)
            a = DecisionAgent(align_at=(s.EDGE, 0.0), max_blur_um=LIMIT)
            a._check_optics(BudgetedSession(s, 600, 150))
            got[a._diagnosis()] += 1
            n.append(s.n)
        print(f"{kind:14s}" + "".join(f"{got[q]:13d}" for q in names) + f"{np.mean(n):13.1f}", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:3]))
