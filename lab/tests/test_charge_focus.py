"""nj_fsm on asic: focus brackets run beside the searched fields (request 04: every re-exposure charges)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab.envs.proxy import ProxyEnv  # noqa: E402
from lab.policies import get_policy  # noqa: E402
from lab.session import LabSession, RunOver  # noqa: E402
from lab.tasks import load_tasks  # noqa: E402
from lab.tests.test_lab import TM  # noqa: E402

LIVE = json.loads((Path(__file__).resolve().parents[1] / "data" / "live_params.json").read_text())


class TestChargeAwareFocus(unittest.TestCase):
    def _trace(self, tid):
        task = load_tasks()[tid]
        s = LabSession(task, ProxyEnv(task, np.random.default_rng(2)), TM)
        trace, set0, acq0 = [], s.set, s.acquire
        pos = {}

        def set_(**c):
            pos.update({k: c[k] for k in ("stageX", "stageY") if k in c})
            return set0(**c)

        def acq():
            trace.append((s.phase, round(pos.get("stageX", 0) * 1e6, 1), round(pos.get("stageY", 0) * 1e6, 1)))
            return acq0()
        s.set, s.acquire = set_, acq
        p = {**LIVE[tid]["params"], "detect_mode": "grating", "golden_min_snr": 0.0}
        try:
            get_policy("nj_fsm")(s, task, np.random.default_rng(0), params=p)
        except RunOver:
            pass
        return trace, p

    def test_track_frames_never_repeat_a_searched_field(self):
        for tid in ("hunt-track-crack", "hunt-track-short"):
            trace, p = self._trace(tid)
            x0 = float(p["survey_points_um"].split(",")[0])
            focus = [t for t in trace if t[0] in ("focus", "stig")]
            self.assertTrue(focus, tid)
            # every focus or stigmator frame is at least one survey field (54 um) away from the searched column
            self.assertTrue(all(abs(t[1] - x0) > 50 for t in focus), (tid, focus[:3]))
            surveys = [t for t in trace if t[0] == "survey"]
            self.assertEqual(len(surveys), len(set(surveys)), tid)    # each survey tile exposed once


    def test_away_directions(self):
        from lab.policies import nj_fsm

        task = load_tasks()["hunt-gap-particle"]
        s = LabSession(task, ProxyEnv(task, np.random.default_rng(1)), TM)
        r = nj_fsm._Run(s, task, {**nj_fsm.DEFAULTS, "focus_away_fields": 1.5, "focus_away_axis": "x_box",
                                  "candidate_boxes_um": "112,241,-100,100;-241,-112,-100,100"})
        vm, f = 9300.0, 1.5 * 0.127 / 9300.0
        self.assertAlmostEqual(r._away(230e-6, 0.0, vm)[0], -f)      # outer end of the right comb: inwards
        self.assertAlmostEqual(r._away(120e-6, 0.0, vm)[0], f)
        self.assertAlmostEqual(r._away(-230e-6, 0.0, vm)[0], f)      # left comb: towards its centre
        r.p.update(focus_away_axis="x_out", focus_away_fields=1.0)
        self.assertGreater(r._away(520e-6, 0.0, vm)[0], 0)
        self.assertLess(r._away(-520e-6, 0.0, vm)[0], 0)
        r.p.update(focus_away_axis="x", focus_away_fields=-2.5)
        self.assertLess(r._away(-414e-6, 0.0, vm)[0], 0)            # track-short: fixed side


    def test_answer_is_corrected_for_charge_drift(self):
        from lab.policies import nj_fsm
        from lab.tests.test_drift import Specimen, readouts

        task = load_tasks()["hunt-track-crack"]
        s = LabSession(task, ProxyEnv(task, np.random.default_rng(1)), TM)
        r = nj_fsm._Run(s, task, dict(nj_fsm.DEFAULTS))
        n = (0.6, 0.8)
        px, sx, sy = 0.127 / 4700 / 1024, 5e-6, -3e-6
        sp = Specimen()
        ro_a, ro_b = readouts(px, sx, sy, 0.2e-6), readouts(px, sx, sy, 1.5e-6)
        r.hist = [(sp.frame(px, sx, sy, 0.2e-6, n, seed=1), ro_a), (sp.frame(px, sx, sy, 1.5e-6, n, seed=2), ro_b)]
        x, y = r.drift_fix(sx, sy, ro_b)
        self.assertAlmostEqual(x, sx - 1.5e-6 * n[0], delta=0.1e-6)
        self.assertAlmostEqual(y, sy - 1.5e-6 * n[1], delta=0.1e-6)
        # small drift (below 0.1 x tolerance) or no drift text: unchanged
        self.assertEqual(r.drift_fix(sx, sy, readouts(px, sx, sy, 0.03e-6)), (sx, sy))
        self.assertEqual(r.drift_fix(sx, sy, {"pixel": px, "stage": {"x": sx, "y": sy}}), (sx, sy))


if __name__ == "__main__":
    unittest.main()
