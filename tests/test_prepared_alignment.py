"""Offline tests for v2.2 (prepared alignment): line-focus astigmatism and the calibrator (no network)."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from test_coarse_to_fine_alignment import TRUE_FOCUS, MagSession  # noqa: E402

from sem_defect_hunt.coarse_to_fine_alignment import CoarseToFineCalibrator, curve_width_m  # noqa: E402
from sem_defect_hunt.prepared_alignment import (  # noqa: E402
    LfaModel,
    PreparedCalibrator,
    Sample,
    blur_orientation,
    line_foci,
    stig_from_line_foci,
)
from sem_defect_hunt.specimen_prep import block_structure, texture_map  # noqa: E402

# Offline simulator (scripts/benchmark_alignment.py): line foci at z -+ 4 |stig| depth units, the lower
# one with sharp edges at phi / 2. At 10,000x the depth is 0.5 x curve_width_m = 25 um.
SYNTH = LfaModel(k_um=4 * 0.5 * curve_width_m(10000) * 1e6, offset_deg=0.0, sign=1.0)


class StageSession(MagSession):
    """MagSession with a stage, a scan rotation and `.session.readouts()` (LiveAlignmentSession-like)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.c.update(stageX=0.0, stageY=0.0, srot=0.0)
        self.session = self

    def readouts(self):
        return {"stage": {"wd": self.wd}, "t": 0.0}


def cpu_pattern(theta_low, theta_high):
    """Measured cpu shape (stig error 0.3, stigX): direction ratio and sharpness (relative) across focus;
    line foci at -45 / +45 um, isotropic at the midpoint."""
    ratio = {-90: .76, -75: .58, -60: .35, -45: .24, -30: .34, -15: .56, 0: .92, 15: .68, 30: .42, 45: .29,
             60: .46, 75: .67, 90: .86}
    score = {-90: .08, -75: .09, -60: .12, -45: .20, -30: .15, -15: .125, 0: .12, 15: .125, 30: .145, 45: .18,
             60: .12, 75: .09, 90: .08}
    out = []
    for df, r in ratio.items():
        th = theta_low if df < 0 else (theta_high if df > 0 else 10.0)
        out.append(Sample(TRUE_FOCUS + df * 1e-6, th, r, score[df]))
    return out


class LineFocusTest(unittest.TestCase):
    def test_orientation_of_directional_blur(self):
        rng = np.random.default_rng(0)
        noise = rng.normal(size=(192, 256))
        th, r = blur_orientation(ndi.gaussian_filter(noise, (0.7, 5.0)))  # blurred along x
        self.assertGreater(abs(th), 80)  # the remaining sharp gradients run along y
        self.assertLess(r, 0.3)
        _, r_iso = blur_orientation(ndi.gaussian_filter(noise, 2.0))
        self.assertGreater(r_iso, 0.8)

    def test_line_foci_from_measured_cpu_shapes(self):
        # (stig error direction phi, measured theta at the lower / upper line focus), live cpu, srot 0
        for phi, (lo, hi) in {0: (-90, 0), 90: (49, -49), 45: (73, -19)}.items():
            lf = line_foci(cpu_pattern(lo, hi))
            self.assertIsNotNone(lf)
            self.assertAlmostEqual(lf.low_m, TRUE_FOCUS - 45e-6, places=9)
            self.assertAlmostEqual(lf.high_m, TRUE_FOCUS + 45e-6, places=9)
            self.assertAlmostEqual(lf.mid_m, TRUE_FOCUS, places=9)
            self.assertAlmostEqual(lf.amplitude(), 0.3, places=6)
            ex, ey = stig_from_line_foci(lf)
            want = 0.3 * np.cos(np.radians(phi)), 0.3 * np.sin(np.radians(phi))
            self.assertLess(np.hypot(ex - want[0], ey - want[1]), 0.07, (phi, ex, ey))

    def test_scan_rotation(self):
        lf = line_foci(cpu_pattern(-90, 0))
        # sandbox (measured, srot 0.5 rad): the astigmatism is in the scan frame, srot changes nothing
        self.assertEqual(stig_from_line_foci(lf, srot_rad=0.0), stig_from_line_foci(lf, srot_rad=0.5))
        # a column-fixed astigmatism turns with the scan: 45 deg in the image = 90 deg in stig space
        col = LfaModel(srot_coupling=1.0)
        a = stig_from_line_foci(lf, col, srot_rad=0.0)
        b = stig_from_line_foci(lf, col, srot_rad=np.radians(45))
        self.assertAlmostEqual(np.hypot(*a), np.hypot(*b), places=9)
        self.assertGreater(np.hypot(a[0] - b[0], a[1] - b[1]), 0.3)

    def test_single_edge_has_no_second_line_focus(self):
        # mems-like: one edge direction at every focus -> no orientation flip -> no line foci
        samples = [Sample(TRUE_FOCUS + d * 1e-6, 2.0, 0.15 + 0.004 * abs(d), 1.0) for d in range(-90, 91, 15)]
        self.assertIsNone(line_foci(samples))

    def test_isotropy_weight_prefers_texture_over_an_edge(self):
        rng = np.random.default_rng(3)
        img = np.full((192, 256), 20000.0)
        img[:, 64:128] += 20000.0 * (np.arange(64)[None, :] > 31)            # a straight edge in block column 3
        img[96:160, 160:224] += 8000.0 * ndi.gaussian_filter(rng.normal(size=(64, 64)), 1.5)  # texture
        img = np.clip(img + rng.normal(0, 300, img.shape), 0, 65535).astype(np.uint16)
        e, r = block_structure(img)
        iso = texture_map(img, isotropy=True)
        edge_block, tex_block = (2, 3), (3, 5)
        self.assertLess(r[edge_block], 0.2)
        self.assertGreater(r[tex_block], 0.5)
        self.assertGreater(iso[tex_block], iso[edge_block])


class PreparedCalibratorTest(unittest.TestCase):
    def run_both(self, stig, focus_off_um, seed=5, lfa_method="walk"):
        out = {}
        for name in ("v21", "v22"):
            s = StageSession(TRUE_FOCUS + focus_off_um * 1e-6, stig=stig, seed=seed)
            if name == "v21":
                cal = CoarseToFineCalibrator()
                r = cal.align_column(s, init_readouts={**s.get(), "stage": {"wd": s.wd}})
            else:
                cal = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH, lfa_method=lfa_method)
                r = cal.align_column(s)
            out[name] = (r, cal, s)
        return out

    def test_large_astigmatism_is_corrected(self):
        for method, tag in (("walk", "walk ("), ("probe", "jump (")):
            with self.subTest(method=method):
                res = self.run_both(stig=(0.3, 0.12), focus_off_um=-120, lfa_method=method)
                r, cal, s = res["v22"]
                self.assertEqual(cal.last_result.status, "ready")
                self.assertTrue(cal.last_result.line_foci["decision"].startswith(tag), cal.last_result.line_foci)
                self.assertLess(np.hypot(r.stig_x, r.stig_y), 0.06, cal.last_result.line_foci)
                self.assertLess(abs(r.focus_m - TRUE_FOCUS), 12e-6)
                self.assertEqual(s.frames, r.frames_used)
                self.assertEqual(s.c["focus"], r.focus_m)  # the last frame is at the reported settings

    def test_small_astigmatism_needs_no_jump(self):
        # 0.078 puts the line foci 8 um from focus: no line focus, and no worse than v2.1
        res = self.run_both(stig=(0.06, -0.05), focus_off_um=80)
        r, cal, _ = res["v22"]
        r1 = res["v21"][0]
        self.assertEqual(cal.last_result.status, "ready")
        self.assertLessEqual(np.hypot(r.stig_x, r.stig_y), np.hypot(r1.stig_x, r1.stig_y) + 0.01)
        self.assertEqual(cal.last_result.line_foci.get("decision"), "not at a line focus")

    def test_revisit_corrects_the_axis_left_behind(self):
        # stigY dominates the first stigX search; without the revisit stigX keeps its error (0.079)
        out = {}
        for revisit in (False, True):
            s = StageSession(TRUE_FOCUS + 91.1e-6, stig=(0.0789, 0.1896), seed=10)
            cal = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH, stig_revisit=revisit)
            out[revisit] = cal.align_column(s)
        self.assertGreater(np.hypot(out[False].stig_x, out[False].stig_y), 0.06)
        self.assertLess(np.hypot(out[True].stig_x, out[True].stig_y), 0.03)

    def test_low_magnification_skips_the_stigmators(self):
        s = StageSession(TRUE_FOCUS + 150e-6, stig=(0.2, 0.0), mag=2000)
        cal = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH)
        r = cal.align_column(s)
        self.assertEqual((r.stig_x, r.stig_y), (0.2, 0.0))
        self.assertEqual(cal.last_result.stigmation, "skipped")
        self.assertNotIn("stig", {e["phase"].split("@")[0] for e in cal.last_result.log})

    def _patched(self, hold_first: bool):
        """Fake survey (records calls, moves the stage 20 um) and optionally a first pass that holds."""
        import dataclasses

        import sem_defect_hunt.prepared_alignment as pa

        calls, orig_fs, orig_aa = [], pa.find_structure, pa.adaptive_align

        def fake_fs(live, **kw):
            calls.append(kw)
            live.set(stageX=live.get()["stageX"] + 20e-6)
            return {"dx_um": 20.0, "dy_um": 0.0}

        def fake_aa(*a, **kw):
            r = orig_aa(*a, **kw)
            if hold_first and not calls:
                return dataclasses.replace(r, status="hold")
            return r

        pa.find_structure, pa.adaptive_align = fake_fs, fake_aa
        self.addCleanup(setattr, pa, "find_structure", orig_fs)
        self.addCleanup(setattr, pa, "adaptive_align", orig_aa)
        return calls

    def test_survey_only_on_demand(self):
        calls = self._patched(hold_first=False)
        s = StageSession(TRUE_FOCUS - 120e-6, stig=(0.3, 0.12), seed=5)
        cal = PreparedCalibrator(coat="never", find_patch=True, lfa_model=SYNTH)
        cal.align_column(s)
        self.assertEqual(calls, [])  # first field aligned: no survey frames spent
        self.assertEqual(cal.last_result.moved_um, (0.0, 0.0))

    def test_survey_after_a_hold_then_back_to_start(self):
        calls = self._patched(hold_first=True)
        s = StageSession(TRUE_FOCUS - 120e-6, stig=(0.3, 0.12), seed=5)
        cal = PreparedCalibrator(coat="never", find_patch=True, lfa_model=SYNTH)
        r = cal.align_column(s)
        self.assertEqual(len(calls), 1)
        self.assertEqual(cal.last_result.moved_um, (20.0, 0.0))
        self.assertEqual(cal.last_result.status, "ready")  # the patch pass replaces the hold
        self.assertEqual(s.c["stageX"], 0.0)  # returned to the start field
        self.assertIn("patch_alignment", [p.get("step") for p in cal.last_result.prep])
        self.assertLess(abs(r.focus_m - TRUE_FOCUS), 12e-6)
        self.assertEqual(s.frames, r.frames_used)

    def test_options_are_checked(self):
        with self.assertRaises(ValueError):
            PreparedCalibrator(coat="always")
        with self.assertRaises(ValueError):
            PreparedCalibrator(remedy="low_kv")
        with self.assertRaises(ValueError):
            PreparedCalibrator(lfa_method="both")


if __name__ == "__main__":
    unittest.main()


class FakeChamber:
    """LiveAlignmentSession-like chamber: vent 3 s, pump 7 s, as measured in the sandbox."""

    def __init__(self, coat_locked=False):
        self.t, self.vac, self.coat, self.beam, self.coat_locked = 0.0, "vac", "none", True, coat_locked
        self.pending = None  # (state, ready time)
        self.waits = 0
        self.session = self

    def readouts(self):
        return {"t": self.t, "vacuum": self.vac, "coat": self.coat, "beam": self.beam}

    def act(self, name):
        if name == "vent":
            self.pending, self.beam = ("vented", self.t + 3.0), False
        elif name == "pump":
            self.pending = ("vac", self.t + 7.0)
        elif name == "beamOn":
            self.beam = self.vac == "vac"

    def set(self, **c):
        if "coat" in c:
            if self.coat_locked:
                raise ValueError("Instrument refused {'coat': 'locked'}")
            self.coat = c["coat"]

    def wait(self, s):
        self.waits += 1
        self.t += s
        if self.pending and self.t >= self.pending[1] - 1e-9:
            self.vac, self.pending = self.pending[0], None
        return {"readouts": self.readouts()}


class CoatTest(unittest.TestCase):
    def test_coat_uses_few_requests(self):
        from sem_defect_hunt.specimen_prep import coat
        ch = FakeChamber()
        t = coat(ch)
        self.assertEqual((ch.vac, ch.coat, ch.beam), ("vac", "au", True))
        self.assertAlmostEqual(t["vent_s"], 3.0)
        self.assertAlmostEqual(t["pump_s"], 7.0)
        self.assertLessEqual(ch.waits, 5)

    def test_locked_coat_restores_vacuum_and_beam(self):
        from sem_defect_hunt.specimen_prep import coat
        ch = FakeChamber(coat_locked=True)
        with self.assertRaises(ValueError):
            coat(ch)
        self.assertEqual((ch.vac, ch.coat, ch.beam), ("vac", "none", True))
