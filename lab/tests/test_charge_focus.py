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
        p = {**LIVE[tid]["params"], "detect_mode": "grating", "golden_min_snr": 0.0, "confirm": False}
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


    def test_stig_once_reuses_the_first_scan(self):
        from lab.policies import nj_fsm

        task = load_tasks()["hunt-gap-particle"]
        for once, calls in ((False, 4), (True, 2)):
            s = LabSession(task, ProxyEnv(task, np.random.default_rng(1)), TM)
            r = nj_fsm._Run(s, task, {**nj_fsm.DEFAULTS, "stig_once": once})
            seen = []
            r.bracket = lambda key, c, st, n, ph: (seen.append(key) or (0.05, 2.0))
            r.stig()
            r.stig()
            self.assertEqual(len(seen), calls, once)
            self.assertEqual(any(e.get("stig") == "reused" for e in r.log), once)
            self.assertAlmostEqual(r.c["stigX"], 0.05)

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


    def test_box_x_margin(self):
        from lab.policies import nj_fsm

        task = load_tasks()["hunt-gap-particle"]
        s = LabSession(task, ProxyEnv(task, np.random.default_rng(1)), TM)
        r = nj_fsm._Run(s, task, {**nj_fsm.DEFAULTS, "candidate_boxes_um": "-231.7,-113.6,-114.1,119.1",
                                  "box_x_margin_um": 8.0})
        self.assertFalse(r._in_boxes(-226.7e-6, 63.7e-6))         # s731 finger end
        self.assertTrue(r._in_boxes(-180e-6, 63.7e-6))
        self.assertFalse(r._in_boxes(-118e-6, 0.0))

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
        from lab.recog.drift import DriftTracker

        r.tracker = DriftTracker()
        r.tracker.add(sp.frame(px, sx, sy, 0.2e-6, n, seed=1), ro_a)
        r.tracker.add(sp.frame(px, sx, sy, 1.5e-6, n, seed=2), ro_b)
        x, y = r.drift_fix(sx, sy, ro_b)
        self.assertAlmostEqual(x, sx - 1.5e-6 * n[0], delta=0.1e-6)
        self.assertAlmostEqual(y, sy - 1.5e-6 * n[1], delta=0.1e-6)
        # small drift (below 0.1 x tolerance) or no drift text: unchanged
        self.assertEqual(r.drift_fix(sx, sy, readouts(px, sx, sy, 0.03e-6)), (sx, sy))
        self.assertEqual(r.drift_fix(sx, sy, {"pixel": px, "stage": {"x": sx, "y": sy}}), (sx, sy))

    def test_track_drift_reference_frame(self):
        trace, p = self._trace("hunt-track-crack")
        ref = [t for t in trace if t[0] == "drift_ref"]
        self.assertEqual(len(ref), 1)
        self.assertEqual((ref[0][1], ref[0][2]), (-520.0, -135.0))
        seed = [t for t in trace if t[0] == "drift_seed"]
        self.assertEqual([(t[1], t[2]) for t in seed], [(-520.0, -135.0)])
        # the pre-focus bracket runs on the neighbouring band, not on the blank corner
        first_focus = [t for t in trace if t[0] == "focus"][0]
        self.assertAlmostEqual(first_focus[1], -406.0)

    def test_track_brackets_walk_fresh_fields(self):
        for tid in ("hunt-track-crack", "hunt-track-short"):
            trace, p = self._trace(tid)
            br = [(t[1], t[2]) for t in trace if t[0] in ("focus", "stig")]
            self.assertGreaterEqual(len(br), 5, tid)
            self.assertEqual(len(br), len(set(br)), (tid, br))       # no bracket field exposed twice
            self.assertTrue(all(-150 <= y <= 252 for _, y in br), (tid, br))

    def test_flat_bracket_keeps_prior(self):
        from lab.policies import nj_fsm

        task = load_tasks()["hunt-track-crack"]
        s = LabSession(task, ProxyEnv(task, np.random.default_rng(1)), TM)
        r = nj_fsm._Run(s, task, dict(nj_fsm.DEFAULTS))
        r.c["focus"] = 0.0099
        r.write = lambda phase, **c: r.c.update(c)
        r.frame = lambda phase: (np.full((48, 64), 0.5) + 0.01 * np.random.default_rng(0).random((48, 64)), {})
        self.assertFalse(r.fine_focus())
        self.assertEqual(r.pending["focus"], 0.0099)


    def test_gap_comb_overview_flow(self):
        trace, p = self._trace("hunt-gap-particle")
        phases = [t[0] for t in trace]
        self.assertIn("overview", phases)                       # one overview at (0, 0) after the pre-focus
        ov = [t for t in trace if t[0] == "overview"][0]
        self.assertEqual((ov[1], ov[2]), (0.0, 0.0))
        self.assertLess(phases.index("focus"), phases.index("overview"))
        self.assertIn("survey", phases)                         # proxy: no comb found, fixed points

    def test_tiles_inside_real_comb_boxes(self):
        import json as _json
        from PIL import Image
        from lab.policies import nj_fsm
        from lab.recog.comb import find_combs

        d = Path.home() / "nano_jacket/data/live_captures_fable/06_comb_overview/soimems_s7"
        files = sorted(d.glob("*ov250_focused*.png")) if d.exists() else []
        if not files:
            self.skipTest("request 06 frames not on this machine")
        img = np.asarray(Image.open(files[0])).astype(np.float32) / 65535.0
        px = 0.127 / 250 / img.shape[1]
        boxes = find_combs(img, px, (0.0, 0.0))
        self.assertEqual(len(boxes), 2)
        pts = nj_fsm._Run._grid_in_boxes(boxes, 1650.0)
        self.assertTrue(all(any(b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1 for b in boxes) for x, y in pts))
        self.assertFalse(any(abs(x - 211e-6) < 20e-6 for x, _ in pts))   # s7: the column at X +211 has no fingers
        self.assertLessEqual(len(pts), 24)


if __name__ == "__main__":
    unittest.main()
