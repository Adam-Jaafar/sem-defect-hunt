"""DecisionAgent with a rendered scene (scripts/decision_scene.py). Numbers in the names refer to the review of commit ea08752f."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_calibrators import AstigmaticSession  # noqa: E402
from decision_scene import WireScene  # noqa: E402
from sem_defect_hunt import decision_agent as D  # noqa: E402
from sem_defect_hunt.decision_agent import BudgetedSession, BudgetExhausted, DecisionAgent, as_tiles  # noqa: E402
from sem_defect_hunt.decision_checks import Optics, charge_drift_um, charged, diagnose, optics_error, peak_verdict  # noqa: E402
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
        self.assertLess(r.actions, 16)                           # 4 of them measure the focus at the target

    def test_calibration_when_blurred(self):
        s, c = WireScene(target=(5e-6, 0.0), focus_error=0.0), Calibrator()
        s.c["focus"] += 250e-6                                   # too far for two focus moves
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=c, align_at=self.BORDER, focus_from_wd=1.0)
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

    def test_a_detector_made_for_one_task_is_used_for_that_task_only(self):
        class RefFreeDetector(Detector):
            def __init__(self, task_id):
                super().__init__(None)
                self.task_id = task_id

        briefs = {"pad-crack": "Find a narrow crack in a gold contact pad.", "gap-particle": "a particle in a gap between the fingers",
                  "track-short": "a particle that connects two neighbouring wires", "track-crack": "a complete break in a wire",
                  "particle-find": "the large loose particle", "patch-etched": "where both the film and the pillars are missing"}
        for task, brief in briefs.items():
            for name in ("hunt-" + task, "try-hunt-" + task):
                p = plan_for(brief, [RefFreeDetector(name)])
                self.assertEqual((p.task, p.trusted), (task, task != "patch-etched"))      # the square could not be checked yet
                if p.trusted:
                    self.assertEqual((p.confirm_snr, p.typical_snr), (8.0, 12.0))
            self.assertFalse(plan_for(brief, [RefFreeDetector("hunt-other")]).trusted)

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
            for n in (3, 5):
                o = optics_error(f[:n], make(), 35.0)
                want = "exposure" if any(q in name.split() for q in ("0", "65535", "255")) else "no_signal"
                self.assertEqual((o.directions, diagnose(o, 0.18)), (0, want), name)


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
                        ("unknown", Optics(5, 0, 0, 0.03, 1)), ("unknown", None), ("no_signal", Optics(directions=0, why="no_signal")), ("changed", Optics(directions=0, why="changed")),
                        ("unknown", Optics(directions=1, why="defocus"))):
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


class V3(unittest.TestCase):
    BORDER = (WireScene.EDGE, 0.0)

    def look(self, s, places=None, **k):
        a = DecisionAgent(Calibrator(), Detector(s), align_at=places or self.BORDER, **k)
        a._check_optics(BudgetedSession(s, 600, 150))
        return a

    def test_turned_sample(self):
        """At 45 degrees the two focus curves of an astigmatic beam look alike along x and y. V2.1 called 4 of 30 such pictures sharp."""
        for deg in (-45, -20, 10, 30, 45):
            for split, diagonal in ((55.0, 0.0), (0.0, 55.0), (-40.0, 40.0)):
                s = WireScene(3, None, split=split, diagonal=diagonal, focus_error=0.0, angle=np.radians(deg))
                self.assertEqual(self.look(s)._diagnosis(), "astigmatism", (deg, split, diagonal))
            self.assertEqual(self.look(WireScene(3, None, focus_error=0.0, angle=np.radians(deg)))._diagnosis(), "sharp", deg)

    def test_false_second_focus(self):
        """One edge direction nearly in focus, the other about 95 um away, where fine wires look sharp again with inverted contrast.
        V2.1 and the first draft of V3 calculated 0.17 um of blur here; it is 0.37."""
        for focus, split in ((58.0, -36.0), (-58.0, 41.0), (-45.0, 52.0), (42.0, -56.0)):
            s = WireScene(3, None, split=split, focus_error=0.0)
            s.c["focus"] += focus * 1e-6
            self.assertNotEqual(self.look(s)._diagnosis(), "sharp", (focus, split))

    def test_settings_come_back(self):
        s = WireScene(3, None, focus_error=0.0, angle=0.4)
        s.c.update(stigX=0.02, stigY=-0.03, srot=0.5)
        before = {k: s.c[k] for k in ("focus", "stigX", "stigY", "srot")}
        self.look(s)
        self.assertEqual({k: s.c[k] for k in before}, before)

    def test_parallel_wires_prove_nothing(self):
        self.assertEqual(self.look(WireScene(3, None, focus_error=0.0), (0.0, 0.0))._diagnosis(), "unknown")

    def test_next_place_when_the_first_is_useless(self):
        s, c = WireScene(target=(5e-6, 0.0), focus_error=0.0), Calibrator()
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=c, align_at=[(0.0, 100e-6), self.BORDER])
        self.assertEqual((c.runs, r.status), (0, D.VERIFIED))

    def test_picture_that_changes_by_itself(self):
        class Charges(WireScene):
            def acquire(self):
                f, ro = super().acquire()
                self.shots = getattr(self, "shots", 0) + 1
                return (f // (1 + self.shots // 3)).astype(np.uint16), ro

        self.assertEqual(self.look(Charges(3, None, focus_error=0.0))._diagnosis(), "changed")

    def test_slow_drift_is_taken_out(self):
        class Drifts(WireScene):
            def acquire(self):
                f, ro = super().acquire()
                self.shots = getattr(self, "shots", 0) + 1
                return (f * (1 - 0.02 * self.shots)).astype(np.uint16), ro

        self.assertEqual(self.look(Drifts(3, None, focus_error=0.0))._diagnosis(), "sharp")

    def test_stage_that_did_not_arrive(self):
        class Stuck(WireScene):
            def readouts(self):
                ro = super().readouts()
                ro["stage"]["x"] += 5e-6
                return ro

        self.assertEqual(self.look(Stuck(3, None, focus_error=0.0))._diagnosis(), "changed")

    def test_black_picture(self):
        s = WireScene(3, None, focus_error=0.0)
        s.c["brightness"] = -90.0
        self.assertEqual(self.look(s)._diagnosis(), "exposure")

    def test_black_tile_is_not_an_empty_tile(self):
        class Hole(WireScene):
            def acquire(self):
                f, ro = super().acquire()
                return (f * 0 if abs(self.c["stageX"] - TILES[2][0]) < 1e-6 and self.c["mag"] == 2000 else f), ro

        class Nothing(Detector):
            def detect(self, frame, mag, srot_rad=0.0):
                return SimpleNamespace(snr=1.0, delta_stage_x_m=0.0, delta_stage_y_m=0.0, approx_span_px=806.0), None

        for scene, want in ((Hole, D.UNRESOLVED), (WireScene, D.NOT_FOUND)):
            s = scene(target=None, focus_error=0.0)
            self.assertEqual(DecisionAgent(Calibrator(), Nothing(s), align_at=self.BORDER).find(s, TILES, 2000, 4000).status, want)

    def test_starts_far_out_of_focus(self):
        for z in (-500, 450):
            s, c = WireScene(target=(5e-6, 0.0), focus_error=0.0), Calibrator()
            s.c["focus"] += z * 1e-6
            r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=c, align_at=self.BORDER)
            self.assertEqual((c.runs, r.status), (0, D.VERIFIED), z)


class RealCalibrator(unittest.TestCase):
    def test_mild_astigmatism_is_removed(self):
        blur = []
        for seed in range(5):
            s = AstigmaticSession(seed, unit_um=250.0)
            r = DirectionalSplitCalibrator().align_column(s, init_readouts={**s.readouts(), **s.get()})
            s.set(focus=r.focus_m, stigX=r.stig_x, stigY=r.stig_y)
            blur.append(s.blur_um())
        self.assertLess(np.median(blur), 0.12)


class Review3(unittest.TestCase):
    """The five failures found in the review of the third version, and what live pictures added to it."""
    EDGE = WireScene.EDGE

    def check(self, scene, **k):
        a = DecisionAgent(Calibrator(), Detector(scene), align_at=(self.EDGE, 0.0), **k)
        a._check_optics(BudgetedSession(scene, 600, 150))
        return a

    # 1: nothing is carried over from one hunt to the next
    def test_second_hunt_with_the_same_agent_checks_again(self):
        a = DecisionAgent(align_at=(self.EDGE, 170e-6), same_pattern=True, confirm_snr=3.0, typical_snr=2.5, check_first=False)
        for offset in (0.0, 40e-6):
            s = WireScene(3, (0.0, 0.0), focus_error=0.0)
            s.c["focus"] += offset
            r = a.find(s, [(0.0, 0.0)], 4500, 5000)
            self.assertGreater(r.trace[0]["actions"], 5)
            self.assertAlmostEqual(r.checks["blur_um"], s.blur_um(), delta=0.03)

    def test_places_used_up_in_one_hunt_come_back_in_the_next(self):
        a = DecisionAgent(Calibrator(), align_at=[(0.0, 0.0), (1e-6, 0.0)])
        a.places.pop(0)
        a._reset()
        self.assertEqual(a.places, [(0.0, 0.0), (1e-6, 0.0)])

    # 2: the trials are taken around the settings in use
    def test_no_verdict_at_the_end_of_a_stigmator(self):
        for split in (-762, -760, -758):
            s = WireScene(1, None, split=split, unit_um=800, focus_error=0.0)
            s.c["stigX"] = 1.0
            self.assertFalse(self.check(s)._sharp())
            self.assertEqual(s.c["stigX"], 1.0)

    def test_stigmators_of_unknown_strength(self):
        for unit in (100, 150, 400, 800):
            s = WireScene(2, None, split=8.0, diagonal=-14.0, unit_um=unit, focus_error=0.0)
            self.assertAlmostEqual(self.check(s).optics.blur_um, s.blur_um(), delta=0.03)

    def test_stigmators_without_effect_do_not_pass_for_no_astigmatism(self):
        s = WireScene(2, None, diagonal=36.0, unit_um=0.0, focus_error=0.0)
        self.assertFalse(self.check(s)._sharp())

    # 3: noise has edges too
    def test_noise_alone_is_never_sharp(self):
        class Blank(WireScene):
            size = 10

            def acquire(self):
                w, h = map(int, self.c["res"].split("x"))
                a = ndimage.gaussian_filter(self.r.normal(size=(h, w)), self.size)
                a = 0.5 + a * (0.04 / a.std()) + self.r.normal(0, 0.02, a.shape)
                return (np.clip(a, 0, 1) * 65535).astype(np.uint16), self.readouts()

        for seed in range(20, 40):
            for size in (4, 10):
                s = Blank(seed, None, focus_error=0.0)
                s.size = size
                self.assertFalse(self.check(s)._sharp(), (seed, size))

    # 4 and 5: changes between the check and the target
    def hunt(self, fault):
        edge = self.EDGE

        class Local(WireScene):
            def acquire(self):
                at_target = abs(self.c["stageX"] - edge) > 20e-6
                if at_target and "height" in fault:
                    self.surface = 0.0099 + fault["height"]
                if at_target and "focus" in fault:
                    self.c["focus"] = 0.0099 + fault["focus"]
                f, ro = super().acquire()
                if at_target and "fill" in fault and self.c["mag"] == 5000:
                    f.fill(fault["fill"])
                return f, ro

        s = Local(3, (0.0, 0.0), focus_error=0.0)
        a = DecisionAgent(align_at=(edge, 170e-6), same_pattern=True, confirm_snr=3.0, typical_snr=2.5)
        return a.find(s, [(0.0, 0.0)], 4500, 5000), s

    def test_height_change_is_noticed_and_corrected(self):
        for d in (50e-6, 60e-6, -50e-6):
            r, s = self.hunt({"height": d})
            self.assertEqual(r.status, D.VERIFIED)
            self.assertLess(s.blur_um(), 0.2)

    def test_focus_that_will_not_stay_is_never_verified_or_rejected(self):
        for d in (50e-6, 60e-6):
            r, _ = self.hunt({"focus": d})
            self.assertIn(r.status, (D.UNCERTAIN, D.UNRESOLVED))

    def test_unusable_picture_after_zooming_refutes_nothing(self):
        for fill in (0, 65535):
            r, _ = self.hunt({"fill": fill})
            self.assertEqual(r.status, D.UNRESOLVED)

    def test_settings_restored_after_a_bad_calibration_are_not_taken_for_drift(self):
        s = WireScene(target=(5e-6, 0.0), focus_error=0.0, split=-36.0)
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, calibrator=Calibrator(focus=0.0099 + 80e-6), align_at=V21.BORDER)
        self.assertNotIn("has changed", str(r.trace))

    # the server need not report that the specimen is higher at the target than at align_at
    def test_height_difference_that_the_readouts_do_not_show(self):
        edge = self.EDGE

        class Silent(WireScene):
            def readouts(self):
                ro = super().readouts()
                ro["stage"]["wd"] = 0.0099
                return ro

            def acquire(self):
                self.surface = 0.0099 + (self.step if abs(self.c["stageX"] - edge) > 20e-6 else 0.0)
                return super().acquire()

        for split, diagonal in ((0.0, 0.0), (20.0, 15.0)):
            for step in (-80e-6, -50e-6, -30e-6, 20e-6, 40e-6, 60e-6):
                s = Silent(3, (0.0, 0.0), focus_error=0.0, split=split, diagonal=diagonal)
                s.step = step
                a = DecisionAgent(align_at=(edge, 170e-6), same_pattern=True, confirm_snr=3.0, typical_snr=2.5)
                r = a.find(s, [(0.0, 0.0)], 4500, 5000)
                s.surface = 0.0099 + step
                self.assertNotIn(r.status, (D.NOT_FOUND, D.REJECTED), step)
                if r.status == D.VERIFIED:
                    self.assertLess(s.blur_um(), 0.2, step)

    def test_noise_at_the_target_does_not_move_the_focus(self):
        moved = []
        for seed in range(12):
            s = WireScene(seed, None, focus_error=0.0, noise=0.2)
            a = self.check(s)
            s.pattern = lambda x, y, px: 0.3 + 0.0 * (x + y)
            said = a._local_focus(BudgetedSession(s, 600, 150), 0.0, 0.0)
            moved.append(abs(s.c["focus"] - s.surface) * 1e6)
            self.assertIn(said[0], ("not testable", "unstable"))
        self.assertLess(max(moved), 1e-6)

    # live: every further picture of the same field is charged more
    def test_each_picture_of_the_check_on_a_fresh_field(self):
        s, seen = WireScene(1, None, focus_error=0.0), []
        acquire = s.acquire
        s.acquire = lambda: (seen.append((s.c["stageX"], s.c["stageY"])), acquire())[1]
        a = self.check(s, align_step=(0.0, 25e-6))
        self.assertEqual(len(set(seen)), len(seen))
        self.assertAlmostEqual(a.optics.blur_um, 0.0, delta=0.03)


class ChargingScene(WireScene):
    """White above 3000x until the voltage is low or the vacuum poor. Another voltage needs another focus."""

    def __init__(self, *a, at=lambda s: True, drift=0.0, flag=True, **k):
        super().__init__(*a, **k)
        self.c.update(hv=5000, lowVac=False, coat="none")
        self.at, self.drift, self.flag, self.base = at, drift, flag, self.surface

    def charging(self):
        return self.c["hv"] > 2500 and not self.c["lowVac"] and self.c["mag"] > 3000 and self.at(self)

    def readouts(self):
        ro = super().readouts()
        drift = self.drift if self.c["hv"] > 2500 else 0.0
        ro.update(hv=self.c["hv"], lowVac=self.c["lowVac"], coat=self.c["coat"], charging=self.flag and self.charging(),
                  panel={"stageMeta": f"Z limit \u2265 3.00 mm (touch alarm) \u00b7 eucentric \u00b7 charge drift {drift} \u00b5m"})
        ro["stage"]["wd"] = self.base
        return ro

    def acquire(self):
        self.surface = self.base + (40e-6 if self.c["hv"] != 5000 else 0.0)
        f, ro = super().acquire()
        if self.charging():
            f.fill(65535)
        return f, ro


class Charging(unittest.TestCase):
    EDGE = WireScene.EDGE

    def hunt(self, s, recover=True, **k):
        calls = []

        def procedure(session):
            calls.append(dict(s.c))
            session.set(hv=2000, lowVac=True)
            return "2 kV, low vacuum"

        a = DecisionAgent(align_at=(self.EDGE, 170e-6), same_pattern=True, confirm_snr=3.0, typical_snr=2.5,
                          on_charging=procedure if recover is True else recover or None, **k)
        return a.find(s, [(0.0, 0.0)], 4500, 5000), calls

    def test_recovery_runs_once_then_the_optics_are_checked_again(self):
        s = ChargingScene(3, (0.0, 0.0), focus_error=0.0)
        r, calls = self.hunt(s)
        self.assertEqual((r.status, len(calls)), (D.VERIFIED, 1))
        self.assertLess(s.blur_um(), 0.2)                        # the focus of the old voltage would give 0.22

    def test_without_a_procedure_it_says_so_and_does_not_calibrate(self):
        s = ChargingScene(3, (0.0, 0.0), focus_error=0.0)
        c = Calibrator()
        r = DecisionAgent(c, align_at=(self.EDGE, 170e-6), same_pattern=True, confirm_snr=3.0, typical_snr=2.5).find(s, [(0.0, 0.0)], 4500, 5000)
        self.assertEqual((r.status, r.checks["diagnosis"], c.runs), (D.UNRESOLVED, "charging", 0))

    def test_charging_only_at_the_target(self):
        for flag in (True, False):                               # a white picture counts even when the server reports nothing
            s = ChargingScene(3, (0.0, 0.0), focus_error=0.0, at=lambda s: abs(s.c["stageX"] - self.EDGE) > 20e-6, flag=flag)
            r, calls = self.hunt(s)
            self.assertEqual((r.status, len(calls)), (D.VERIFIED, 1), flag)
            self.assertLess(s.blur_um(), 0.2)

    def test_a_procedure_that_does_not_help_or_is_refused_is_not_repeated(self):
        def refuse(session):
            calls.append(1)
            raise RuntimeError("403: coat is locked in this challenge")

        for useless in (refuse, lambda session: calls.append(1)):
            calls = []
            r, _ = self.hunt(ChargingScene(3, (0.0, 0.0), focus_error=0.0), recover=useless)
            self.assertEqual((r.status, len(calls)), (D.UNRESOLVED, 1))

    def test_any_new_condition_voids_the_check(self):
        for key, value in (("hv", 3000), ("lowVac", True), ("coat", "au")):
            s = ChargingScene(3, (0.0, 0.0), focus_error=0.0, at=lambda s: False)
            look, changed = s.acquire, []

            def acquire():
                if abs(s.c["stageX"] - self.EDGE) > 20e-6 and not changed:
                    changed.append(1)
                    s.c[key] = value                             # somebody else changes it after the check
                return look()

            s.acquire = acquire
            r, _ = self.hunt(s)
            self.assertIn("has changed", str(r.trace), key)
            self.assertEqual(r.status, D.VERIFIED)
            self.assertLess(s.blur_um(), 0.2)

    def test_large_charge_drift_is_not_verified(self):
        s = ChargingScene(3, (0.0, 0.0), focus_error=0.0, at=lambda s: False, drift=1.5)
        r, _ = self.hunt(s, recover=None)
        self.assertEqual((r.status, r.checks["steady"], r.checks["charge_drift_um"]), (D.UNCERTAIN, False, 1.5))
        r, calls = self.hunt(ChargingScene(3, (0.0, 0.0), focus_error=0.0, at=lambda s: False, drift=1.5))
        self.assertEqual((r.status, len(calls)), (D.VERIFIED, 1))

    def test_readouts_of_the_server(self):
        white, grey = np.full((384, 512), 65535, np.uint16), np.random.default_rng(0).normal(57000, 2500, (384, 512)).clip(0, 65535).astype(np.uint16)
        fine = WireScene(1).acquire()[0]
        self.assertEqual([charged(f, {"charging": q}) for f in (white, grey, fine) for q in (True, False)], [True, True, True, False, False, False])
        text = "Z limit \u2265 3.00 mm (touch alarm) \u00b7 eucentric"
        for tail, um in (("", 0.0), (" \u00b7 charge drift 51.1 nm", 0.0511), (" \u00b7 charge drift 8.72 \u00b5m", 8.72)):
            self.assertAlmostEqual(charge_drift_um({"panel": {"stageMeta": text + tail}}), um)
        self.assertEqual(charge_drift_um({}), 0.0)


class FaultyScene(WireScene):
    """Faults near the target, height not reported. small: in the 512x384 pictures of the focus measurement only."""

    def __init__(self, seed, mode="", step=0.0, region=15e-6, **k):
        super().__init__(seed, (0.0, 0.0), focus_error=0.0, **k)
        self.mode, self.step, self.region, self.base, self.near, self.old = mode, step, region, self.surface, 0, None

    def readouts(self):
        ro = super().readouts()
        ro["stage"]["wd"], ro["charging"] = self.base, False
        return ro

    def acquire(self):
        here = abs(self.c["stageX"]) < self.region and abs(self.c["stageY"]) < self.region
        self.surface = self.base + (self.step if here else 0.0)
        f, ro = super().acquire()
        if not here:
            return f, ro
        self.near += 1
        small = self.c["res"] == "512x384"
        if self.mode == "washed" and small:
            ro["charging"], f = True, np.clip(self.r.normal(33000, 1000, f.shape), 0, 65535).astype(np.uint16)
        if self.mode == "elsewhere" and small:
            ro["stage"]["x"] = 80e-6
            f.fill(31000)
        if self.mode == "frozen":
            self.old = f if self.old is None else self.old
            ro["scan"], f = {"frozen": True}, self.old.copy()
        if self.mode == "same file" and small:
            self.old = f if self.old is None else self.old
            f = self.old.copy()
        if self.mode == "drift" and self.c["mag"] == 5000 and not small:
            ro["panel"] = {"stageMeta": "charge drift 8.72 \u00b5m"}
            f = np.roll(f, round(8.72e-6 * f.shape[1] * 5000 / 0.127), axis=1)
        if self.mode == "400 nm":
            ro["panel"] = {"stageMeta": "charge drift 400 nm"}
        if self.mode == "fourth is white" and self.near >= 4:
            ro["charging"] = True
            f.fill(65535)
        return f, ro


class Evidence(unittest.TestCase):
    """Review of V3.1: which picture may prove or refute anything."""

    def hunt(self, s, tiles=((0.0, 0.0),), **k):
        a = DecisionAgent(align_at=(WireScene.EDGE, 170e-6), same_pattern=True, confirm_snr=3.0, typical_snr=2.5, **k)
        r = a.find(s, tiles, 4500, 5000)
        s.surface = s.base + s.step
        return r

    def test_invalid_pictures_neither_verify_nor_refute(self):
        for mode in ("washed", "elsewhere", "frozen", "same file"):
            for seed in (3, 17, 41):
                for step in ((0.0, 0.0), (0.0, 20e-6)):
                    r = self.hunt(FaultyScene(seed, mode, 50e-6), local_step=step)
                    self.assertIn(r.status, (D.UNCERTAIN, D.UNRESOLVED), (mode, seed, step))

    def test_a_shifted_zoom_picture_does_not_refute(self):
        r = self.hunt(FaultyScene(3, "drift"))
        self.assertEqual(r.status, D.UNCERTAIN)
        self.assertAlmostEqual(r.x_m, 0.0, delta=0.6e-6)
        self.assertNotIn("no", [q.get("verdict") for q in r.trace])

    def test_allowed_drift_comes_from_the_task(self):
        brief = "Find the centre of a complete break in a wire on the fourth metal layer (M4)."
        p = plan_for(brief, [type("DefectDetector", (Detector,), {})(None)])
        self.assertAlmostEqual(p.max_drift_m, 0.3e-6)
        self.assertEqual(self.hunt(FaultyScene(3, "400 nm"), max_drift_m=p.max_drift_m).status, D.UNCERTAIN)
        self.assertEqual(self.hunt(FaultyScene(3, "400 nm"), max_drift_m=0.5e-6).status, D.VERIFIED)

    def test_the_order_of_the_regions_does_not_decide(self):
        for tiles in (((0.0, 0.0), (0.0, 40e-6)), ((0.0, 40e-6), (0.0, 0.0))):
            s = FaultyScene(3, step=60e-6)
            self.assertEqual(self.hunt(s, tiles).status, D.VERIFIED, tiles)
            self.assertLess(s.blur_um(), 0.2)

    def test_fresh_fields_spare_the_target(self):
        s = FaultyScene(3, "fourth is white")
        self.assertEqual((self.hunt(s, local_step=(0.0, 20e-6)).status, s.near), (D.VERIFIED, 3))

    def test_fresh_fields_and_a_target_that_alone_is_higher(self):
        for step in (-50e-6, 40e-6, 60e-6):
            s = FaultyScene(17, step=step)
            self.assertEqual(self.hunt(s, local_step=(0.0, 20e-6)).status, D.VERIFIED)
            self.assertLess(s.blur_um(), 0.2)

    def test_measuring_tasks_are_never_verified_by_position(self):
        d = type("RefFreeDetector", (Detector,), {"task_id": "hunt-particle-find"})(None)
        size = "Measure the diameter of the large loose particle in metres."
        self.assertEqual([(p.task, p.trusted, p.answer) for p in (plan_for(size, [d]), plan_for("the large loose particle", [d], "measure"))],
                         [("particle-find", False, "measure")] * 2)
        self.assertTrue(plan_for("Find the centre of the large loose particle on the sample.", [d]).trusted)

    def test_the_clock_of_the_server_decides(self):
        s = BudgetedSession(SimpleNamespace(state=lambda: {"run": {"time_used": 100.0, "actions_used": 10}}, set=lambda **k: "done"), 600, 150)
        s._t0 -= 505.0                                           # 505 s went by here, but not on the server
        self.assertEqual(s.set(focus=0.0099), "done")

    def test_one_action_is_left_for_the_answer(self):
        s = WireScene(1, None)
        n, real = [0], s.set
        s.set = lambda **k: (n.__setitem__(0, n[0] + 1), real(**k))[1]
        DecisionAgent(Calibrator(sets=200), Detector(s), align_at=(WireScene.EDGE, 0.0)).find(s, TILES, 2000, 4000, actions=40)
        self.assertLessEqual(n[0], 39)

    def test_tilt_and_beam_shift_are_removed_first(self):
        s = WireScene(target=(5e-6, 0.0), focus_error=0.0)
        s.c.update(bsX=1e-5, tilt=0.4)
        real = s.readouts
        s.readouts = lambda: {**real(), "stage": {**real()["stage"], "tilt": s.c["tilt"]}}
        r, s, _ = find((5e-6, 0.0, 40, 40), scene=s, align_at=V21.BORDER)
        self.assertEqual((r.status, s.c["bsX"], s.c["tilt"], r.trace[0]["do"]), (D.VERIFIED, 0.0, 0.0, "level"))


if __name__ == "__main__":
    unittest.main()
