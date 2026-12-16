"""DecisionAgent with a rendered scene (scripts/decision_scene.py). Numbers in the names refer to the review of commit ea08752f."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_calibrators import AstigmaticSession  # noqa: E402
from decision_scene import WireScene  # noqa: E402
from sem_defect_hunt import decision_agent as D  # noqa: E402
from sem_defect_hunt.decision_agent import BudgetedSession, BudgetExhausted, DecisionAgent, as_tiles  # noqa: E402
from sem_defect_hunt.decision_checks import Optics, diagnose, far_off, optics_error, peak_verdict  # noqa: E402
from sem_defect_hunt.decision_profiles import plan_for, zoom_for  # noqa: E402
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator  # noqa: E402
from sem_defect_hunt.explorer import CoarseExplorer, Waypoint  # noqa: E402

TILES = [(i * 60e-6, 0.0) for i in range(5)]


class Detector:
    """Knows the truth. things: (x, y, snr in the search, snr after zooming in[, span in px])"""

    def __init__(self, scene, *things):
        self.s, self.things, self.looks = scene, things, []

    def detect(self, frame, mag, srot_rad=0.0):
        x, y, half = self.s.c["stageX"], self.s.c["stageY"], 0.127 / mag / 2
        self.looks.append((x, y, mag))
        seen = [(t[3] if mag > 3000 else t[2], t) for t in self.things if abs(t[0] - x) < half and abs(t[1] - y) < half]
        snr, t = max(seen, default=(2.0, (x + half / 2, y)))
        return SimpleNamespace(snr=snr, delta_stage_x_m=t[0] - x, delta_stage_y_m=t[1] - y,
                               approx_span_px=t[4] if len(t) > 4 else 40.0), None


class Calibrator:
    """Sets the true focus, unless told otherwise."""

    def __init__(self, focus=0.0099, sets=0):
        self.focus, self.sets, self.runs = focus, sets, 0

    def align_column(self, s, init_readouts=None):
        self.runs += 1
        for _ in range(self.sets):
            s.set(focus=0.0105)
        return SimpleNamespace(focus_m=self.focus, stig_x=0.0, stig_y=0.0)


def find(*things, scene=None, calibrator=None, tiles=TILES, find_args=None, **k):
    s = scene or WireScene(target=things[-1][:2] if things else None)
    d, c = Detector(s, *things), calibrator or Calibrator()
    return DecisionAgent(c, d, **k).find(s, tiles, 2000, 4000, **(find_args or {})), s, d


class Hunt(unittest.TestCase):
    def test_finds_the_target_and_never_submits(self):
        r, s, _ = find((125e-6, 3e-6, 30, 30))
        self.assertEqual((r.status, r.ready), (D.VERIFIED, True))
        self.assertAlmostEqual(r.x_m, 125e-6, delta=1e-9)
        self.assertFalse(s.submitted)

    def test_a_calibrator_or_detector_cannot_submit(self):
        with self.assertRaises(PermissionError):
            BudgetedSession(WireScene(), 600, 150).submit(x=0, y=0)

    def test_goes_on_after_a_false_hit(self):
        r, _, _ = find((5e-6, 3e-6, 25, 3), (185e-6, 3e-6, 20, 25))
        self.assertAlmostEqual(r.x_m, 185e-6, delta=1e-9)

    def test_aligns_beside_the_target(self):
        places = []

        class Spy(Calibrator):
            def align_column(self, s, init_readouts=None):
                places.append(s.get()["stageX"])
                return super().align_column(s)

        find((5e-6, 0.0, 30, 30), calibrator=Spy(), align_at=(-40e-6, 0.0))
        self.assertEqual(set(places), {-40e-6})


class Review1Centre(unittest.TestCase):
    def test_stage_ends_on_the_answer(self):
        """The target is in the first tile and other tiles are looked at after it was confirmed."""
        for things in ([(0.0, 0.0, 14, 9)], [(0.0, 0.0, 30, 30)], [(0.0, 0.0, 12, 12), (245e-6, 0.0, 11, 2)]):
            s = WireScene(target=(0.0, 0.0))
            r, s, d = find(*things, scene=s)
            self.assertAlmostEqual(r.x_m, 0.0, delta=1e-9)
            self.assertAlmostEqual(s.c["stageX"], 0.0, delta=1e-9)
            self.assertEqual((d.looks[-1][2], s.c["mag"]), (4000, 4000))

    def test_target_gone_in_the_fresh_picture_is_not_verified(self):
        class Once(Detector):
            def detect(self, frame, mag, srot_rad=0.0):
                if sum(q[2] == 4000 for q in self.looks) >= 1:
                    self.things = ()
                return super().detect(frame, mag, srot_rad)

        s = WireScene(target=(5e-6, 0.0))
        r = DecisionAgent(Calibrator(), Once(s, (5e-6, 0.0, 40, 40))).find(s, TILES, 2000, 4000)
        self.assertEqual((r.status, r.ready), (D.REJECTED, False))

    def test_position_that_keeps_moving_is_not_verified(self):
        class Moves(Detector):
            def detect(self, frame, mag, srot_rad=0.0):
                c, m = super().detect(frame, mag, srot_rad)
                if mag > 3000:
                    c.delta_stage_x_m = 0.8e-6                   # always a bit further, wherever the stage is
                return c, m

        s = WireScene(target=(5e-6, 0.0))
        r = DecisionAgent(Calibrator(), Moves(s, (5e-6, 0.0, 40, 40))).find(s, TILES, 2000, 4000)
        self.assertEqual(r.status, D.UNCERTAIN)
        self.assertFalse(r.checks["centred"])


class Review2Budget(unittest.TestCase):
    def test_nothing_is_sent_when_all_actions_are_used(self):
        s = WireScene()
        s.n = 150
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s)
        self.assertEqual((s.n, r.status, r.ready), (150, D.BUDGET_EXHAUSTED, False))

    def test_never_over_the_limit(self):
        for start in (0, 100, 125, 130, 135, 138, 140, 143, 145, 148, 149):
            s = WireScene(target=(65e-6, 0.0))
            s.n = start
            r, s, _ = find((65e-6, 0.0, 40, 40), scene=s, calibrator=Calibrator(sets=30))
            self.assertLessEqual(s.n, 150, start)
            if r.ready:
                self.assertLess(s.blur_um(), 0.15)                # the wires need about 0.2

    def test_endless_calibrator_is_stopped_and_undone(self):
        s = WireScene(target=(5e-6, 0.0), focus_error=0.0)
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=Calibrator(sets=10**6))
        self.assertLessEqual(s.n, 150)
        self.assertIn("stopped", r.trace[0]["why"])
        self.assertEqual((s.c["focus"], r.status), (0.0099, D.VERIFIED))

    def test_time(self):
        s = WireScene()
        s.t = 595.0
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s)
        self.assertEqual((r.status, s.n), (D.BUDGET_EXHAUSTED, 0))

    def test_guard_refuses_before_sending(self):
        s = WireScene()
        b = BudgetedSession(s, 600, 1)
        b.set(mag=200)
        with self.assertRaises(BudgetExhausted):
            b.set(mag=300)
        self.assertEqual(s.c["mag"], 200)


class Review3Waypoints(unittest.TestCase):
    def test_waypoints_and_pairs(self):
        self.assertEqual(as_tiles([Waypoint(1e-6, 2e-6, 0), (1e-6, 2e-6), [3e-6, 0]]), [(1e-6, 2e-6), (3e-6, 0.0)])

    def test_spiral_goes_straight_in(self):
        tiles = CoarseExplorer().generate_spiral_waypoints(mag=2000, max_radius_m=70e-6)
        self.assertEqual(find((5e-6, 0.0, 40, 40), tiles=tiles)[0].status, D.VERIFIED)


class Review4Brief(unittest.TestCase):
    def test_brief_reaches_every_look(self):
        heard = []

        class Wants(Detector):
            def detect(self, frame, mag, srot_rad=0.0, brief=""):
                heard.append(brief)
                return super().detect(frame, mag, srot_rad)

        s = WireScene(target=(5e-6, 0.0))
        DecisionAgent(Calibrator(), Wants(s, (5e-6, 0.0, 40, 40))).find(s, TILES, 2000, 4000, brief="crack in a gold pad")
        self.assertGreaterEqual(len(heard), 4)
        self.assertEqual(set(heard), {"crack in a gold pad"})


class Review5Physical(unittest.TestCase):
    def test_two_pixels_are_not_enough(self):
        r, _, _ = find((5e-6, 0.0, 40, 40, 2))
        self.assertEqual((r.status, r.ready), (D.UNCERTAIN, False))

    def test_whole_frame_is_not_a_defect(self):
        """On blurred wires the detectors return the middle of the frame, 800 px large: always centred, always found again."""
        class Middle(Detector):
            def detect(self, frame, mag, srot_rad=0.0):
                return SimpleNamespace(snr=40.0, delta_stage_x_m=0.0, delta_stage_y_m=0.0, approx_span_px=806.0), None

        r = DecisionAgent(Calibrator(), Middle(WireScene())).find(WireScene(), TILES, 2000, 4000)
        self.assertEqual(r.status, D.NOT_FOUND)

    def test_large_defect_is_not_refused(self):
        """A 20 um square is 645 px wide at 4000x. It is judged at 2000x instead."""
        class Sized(Detector):
            def detect(self, frame, mag, srot_rad=0.0):
                c, m = super().detect(frame, mag, srot_rad)
                c.approx_span_px = 20e-6 / (0.127 / mag / 1024) if c.snr > 10 else 806.0
                return c, m

        s = WireScene(target=(5e-6, 0.0))
        r = DecisionAgent(Calibrator(), Sized(s, (5e-6, 0.0, 40, 40))).find(s, TILES, 1000, 4000)
        self.assertEqual((r.status, s.c["mag"]), (D.VERIFIED, 2000))

    def test_small_rest_of_blur_is_accepted(self):
        r, s, _ = find((5e-6, 0.0, 40, 40), calibrator=Calibrator(focus=0.0099 + 12e-6))
        self.assertTrue(r.ready)

    def test_blurred_picture_is_not_ready(self):
        r, _, _ = find((5e-6, 0.0, 40, 40), calibrator=Calibrator(focus=0.0099 + 40e-6))
        self.assertEqual((r.status, r.checks["focus"]), (D.UNCERTAIN, "blurred"))

    def test_diagonal_astigmatism_on_vertical_wires_is_noticed(self):
        s = WireScene(target=(5e-6, 0.0), diagonal=60.0)
        r, _, _ = find((5e-6, 0.0, 40, 40), scene=s)
        self.assertFalse(r.ready)
        self.assertIn("stigY", r.checks["better_with_other"])

    def test_empty_pictures_prove_nothing(self):
        r = np.random.default_rng(0)
        f = [(r.normal(0.5, 0.05, (200, 200)).clip(0, 1) * 65535).astype(np.uint16) for _ in range(3)]
        self.assertEqual(peak_verdict(*f), ("flat", 0))


class Review6And7(unittest.TestCase):
    def test_blurred_tile_leads_to_a_second_alignment(self):
        class Drifts(WireScene):
            def set(self, **v):
                super().set(**v)
                if self.n == 4:
                    self.c["focus"] += 120e-6

        s, c = Drifts(target=(185e-6, 0.0)), Calibrator()
        r, _, _ = find((185e-6, 0.0, 40, 40), scene=s, calibrator=c, same_pattern=True)
        self.assertGreaterEqual(c.runs, 2)
        self.assertEqual(r.status, D.VERIFIED)

    def test_statuses(self):
        self.assertEqual(find((5e-6, 0.0, 12, 5))[0].status, D.UNCERTAIN)
        self.assertIn(find((5e-6, 0.0, 30, 1))[0].status, (D.REJECTED,))
        self.assertEqual(find(tiles=[])[0].status, D.NOT_FOUND)


class V21(unittest.TestCase):
    BORDER = (WireScene.EDGE, 0.0)

    def test_blur_is_measured_in_um(self):
        for z, split, diagonal in ((0, 0, 0), (20, 0, 0), (-15, 12, 0), (5, -10, 20)):
            s = WireScene(1, None, split=split, diagonal=diagonal, focus_error=0.0)
            s.c["focus"] += z * 1e-6
            a = DecisionAgent(Calibrator(), Detector(s), align_at=self.BORDER)
            a._check_optics(BudgetedSession(s, 600, 150))
            self.assertAlmostEqual(a.optics.blur_um, s.blur_um(), delta=0.03)
            self.assertAlmostEqual(s.c["focus"], s.surface + z * 1e-6, delta=1e-12)      # put back

    def test_no_calibration_when_already_sharp(self):
        c = Calibrator()
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=WireScene(target=(5e-6, 0.0), focus_error=0.0), calibrator=c, align_at=self.BORDER)
        self.assertEqual((c.runs, r.status), (0, D.VERIFIED))
        self.assertLess(r.actions, 12)

    def test_calibration_when_blurred(self):
        s, c = WireScene(target=(5e-6, 0.0), focus_error=0.0), Calibrator()
        s.c["focus"] += 250e-6                                   # too far for two focus moves
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=c, align_at=self.BORDER)
        self.assertEqual((c.runs, r.status), (1, D.VERIFIED))

    def test_useless_calibration_is_not_repeated_and_nothing_is_verified(self):
        s, c = WireScene(target=(5e-6, 0.0), split=60.0, diagonal=90.0), Calibrator()
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=c, align_at=self.BORDER)
        self.assertEqual((c.runs, r.status, r.checks["focus"]), (1, D.UNCERTAIN, "blurred"))

    def test_worse_calibration_is_undone(self):
        s = WireScene(target=(5e-6, 0.0), focus_error=0.0, split=-36.0)
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=Calibrator(focus=0.0099 + 80e-6), align_at=self.BORDER)
        self.assertLess(s.blur_um(), 0.25)
        self.assertFalse(r.ready)

    def test_untrusted_detector_never_verifies(self):
        r, _, _ = find((5e-6, 0.0, 40, 40), trusted=False)
        self.assertEqual(r.status, D.UNCERTAIN)

    def test_detector_is_chosen_by_task(self):
        class DefectDetector(Detector):
            pass

        class VoidAndDefectDetector(Detector):
            pass

        old, new = DefectDetector(None), VoidAndDefectDetector(None)
        pad = "Find the middle of a narrow crack in a gold contact pad on the MEMS sensor."
        self.assertIs(plan_for(pad, [old, new]).detector, new)
        self.assertFalse(plan_for(pad, [old]).trusted)
        self.assertEqual(plan_for("Find the centre of a complete break in a wire on the fourth metal layer (M4).", [old]).task, "track-crack")
        self.assertFalse(plan_for("Measure something else.", [old, new]).trusted)

    def test_zoom_follows_the_size(self):
        self.assertEqual(zoom_for(1e-6, (1000, 5000)), 5000)
        self.assertEqual(zoom_for(100e-6, (1000, 5000)), 1000)
        self.assertAlmostEqual(zoom_for(10e-6, (1000, 5000)), 2540)


class ConstantFrames(unittest.TestCase):
    """Reported after V2: three constant frames were called ("sharp", 2)."""

    def frames(self):
        r = np.random.default_rng(0)
        shape = (192, 256)
        for v in (0, 32768, 65535):
            yield f"constant {v}", lambda v=v: np.full(shape, v, np.uint16)
        for v in (0, 120, 255):
            yield f"constant 8 bit {v}", lambda v=v: np.full(shape, v, np.uint8)
        yield "one pixel", lambda: np.where(np.arange(192 * 256).reshape(shape) == 9000, 33000, 32768).astype(np.uint16)
        yield "last bit", lambda: (32768 + r.integers(0, 2, shape)).astype(np.uint16)
        yield "rare last bit", lambda: (32768 + (r.random(shape) < 0.02)).astype(np.uint16)
        yield "ramp", lambda: np.broadcast_to(np.linspace(32000, 33500, 256), shape).astype(np.uint16)

    def test_they_prove_nothing(self):
        for name, make in self.frames():
            f = [make() for _ in range(5)]
            self.assertEqual(peak_verdict(*f[:3]), ("flat", 0), name)
            o = optics_error(f[0], tuple(f[1:3]), tuple(f[3:]), 35.0)
            self.assertEqual((o.directions, diagnose(o, 0.18)), (0, "no_signal"), name)
            self.assertEqual(diagnose(far_off(f[0], tuple(f[1:3])), 0.18), "no_signal", name)


class Diagnosis(unittest.TestCase):
    """Defocus, astigmatism, or no target? Decides between moving the focus, calibrating and going on."""
    BORDER = (WireScene.EDGE, 0.0)

    def run_one(self, target=None, focus_um=0.0, things=(), calibrator=None, **beam):
        s, c = WireScene(target=target, focus_error=0.0, **beam), calibrator or Calibrator()
        s.c["focus"] += focus_um * 1e-6
        class Empty(Detector):                                   # like the real ones: nothing found is 800 px large
            def detect(self, frame, mag, srot_rad=0.0):
                q, m = super().detect(frame, mag, srot_rad)
                q.approx_span_px = q.approx_span_px if q.snr > 2 else 806.0
                return q, m

        a = DecisionAgent(c, Empty(s, *things), align_at=self.BORDER)
        return a.find(s, TILES, 2000, 4000), s, c

    def test_table(self):
        for want, o in (("sharp", Optics(5, 5, 5, 0.05, 2)), ("defocus", Optics(40, 5, 5, 0.22, 2)), ("astigmatism", Optics(0, 40, 0, 0.22, 2)),
                        ("unknown", Optics(5, 0, 0, 0.03, 1)), ("unknown", None), ("no_signal", Optics(0, 0, 0, float("inf"), 0))):
            self.assertEqual(diagnose(o, 0.18), want)

    def test_defocus_moves_the_focus_without_calibrating(self):
        for z in (-110, -60, 45, 60, 110):
            r, s, c = self.run_one((5e-6, 0.0), z, [(5e-6, 0.0, 40, 40)])
            self.assertEqual((c.runs, r.status), (0, D.VERIFIED), z)
            self.assertLess(s.blur_um(), 0.18)

    def test_astigmatism_calibrates_once(self):
        r, _, c = self.run_one((5e-6, 0.0), 0, [(5e-6, 0.0, 40, 40)], split=-50.0)
        self.assertEqual((c.runs, r.status, r.checks["diagnosis"]), (1, D.UNCERTAIN, "astigmatism"))

    def test_sharp_and_nothing_there_moves_on(self):
        r, _, c = self.run_one()
        self.assertEqual((c.runs, r.status, r.checks["diagnosis"]), (0, D.NOT_FOUND, "sharp"))
        self.assertEqual(sum(q["do"] == "look" for q in r.trace), len(TILES))

    def test_blurred_and_nothing_seen_does_not_claim_absence(self):
        self.assertEqual(self.run_one(split=60.0, diagonal=90.0)[0].status, D.UNRESOLVED)


class RealCalibrator(unittest.TestCase):
    def test_mild_astigmatism_is_removed(self):
        blur = []
        for seed in range(5):
            s = AstigmaticSession(seed, unit_um=250.0)
            r = DirectionalSplitCalibrator().align_column(s, init_readouts={**s.readouts(), **s.get()})
            s.set(focus=r.focus_m, stigX=r.stig_x, stigY=r.stig_y)
            blur.append(s.blur_um())
        self.assertLess(np.median(blur), 0.12)


if __name__ == "__main__":
    unittest.main()
