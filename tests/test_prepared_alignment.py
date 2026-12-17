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
from sem_defect_hunt.specimen_prep import (  # noqa: E402
    align_aperture,
    align_gun,
    block_structure,
    find_structure,
    streak_fraction,
    texture_map,
)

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


GUN_K = {"gtX": 16.7, "gtY": 16.7, "gsX": 10.0, "gsY": 10.0}  # practice run: 0.1 off gives 0.846 / 0.905


def gun_t(c, opt):
    return float(np.exp(-sum(GUN_K[k] * (c[k] - v) ** 2 for k, v in opt.items())))


class FakeGun:
    """Gun transmission as measured in a practice run: T = exp(-sum k (x - x*)^2), separable."""

    def __init__(self, opt=(0.31, -0.22, 0.15, -0.28)):
        self.opt = dict(zip(("gtX", "gtY", "gsX", "gsY"), opt))
        self.c = {k: 0.0 for k in self.opt}
        self.session, self.writes = self, 0

    def readouts(self):
        return {"gunTransmission": gun_t(self.c, self.opt)}

    def get(self):
        return dict(self.c)

    def set(self, **c):
        self.writes += 1
        self.c.update(c)


class GunStageSession(StageSession):
    """StageSession with a gun: starts misaligned, frames are noise when T is low, and the gun
    controls are rewritten once at frame `rewrite_at` (as seen in the practice run)."""

    def __init__(self, *a, rewrite_at=None, **kw):
        super().__init__(*a, **kw)
        self.opt = {"gtX": -0.0881, "gtY": -0.352, "gsX": 0.1886, "gsY": -0.2806}
        self.c.update(gtX=0.0, gtY=0.0, gsX=0.0, gsY=0.0)
        self.rewrite_at, self.rng = rewrite_at, np.random.default_rng(0)

    def readouts(self):
        return {**super().readouts(), "gunTransmission": gun_t(self.c, self.opt)}

    def acquire(self):
        if self.rewrite_at is not None and self.frames + 1 == self.rewrite_at:
            self.c.update(gtX=-0.1975, gtY=-0.011, gsX=0.124, gsY=-0.0266)
        img, ro = super().acquire()
        t = gun_t(self.c, self.opt)
        if t < 0.5:
            img = np.clip(self.rng.normal(img.mean(), img.std() + 1.0, img.shape), 0, 65535).astype(img.dtype)
        return img, {**ro, "gunTransmission": t}


class SurveyField:
    """A 512 x 384 survey frame: flat noise with one textured patch at pixel (u, v)."""

    def __init__(self, u, v, srot=0.0, rot=0.0):
        rng = np.random.default_rng(1)
        img = rng.normal(20000, 300, (384, 512))
        yy, xx = np.indices((48, 48))
        img[v - 24:v + 24, u - 24:u + 24] += 8000 * np.sin(xx / 2.0) * np.cos(yy / 2.0)
        self.img = np.clip(img, 0, 65535).astype(np.uint16)
        self.c = {"stageX": 0.0, "stageY": 0.0, "srot": srot, "rot": rot, "mag": 10000.0,
                  "brightness": 0.0, "contrast": 50.0, "focus": 0.01, "stigX": 0.0, "stigY": 0.0}

    def get(self):
        return dict(self.c)

    def set(self, **c):
        self.c.update(c)

    def acquire(self):
        return self.img, dict(self.c)


class SurveyTest(unittest.TestCase):
    def test_move_follows_scan_and_stage_rotation(self):
        from sem_defect_hunt.kinematics import pixel_to_stage_delta
        u, v = 400, 100
        for srot, rot in ((0.0, 0.0), (0.445, 4.894)):
            with self.subTest(srot=srot, rot=rot):
                live = SurveyField(u, v, srot, rot)
                move = find_structure(live, survey_mag=200.0)
                block = 512 // block_structure(live.img)[0].shape[1]
                uc, vc = (u // block + 0.5) * block, (v // block + 0.5) * block
                dx, dy = pixel_to_stage_delta(uc, vc, 200.0, srot_rad=srot + rot, image_width=512, image_height=384)
                self.assertAlmostEqual(move["dx_um"], dx * 1e6, delta=1.0)
                self.assertAlmostEqual(move["dy_um"], dy * 1e6, delta=1.0)
                self.assertEqual(live.c["mag"], 10000.0)


class StreakTest(unittest.TestCase):
    def frame(self, seed, streak_rows=(), lines=()):
        rng = np.random.default_rng(seed)
        img = rng.normal(20000, 400, (192, 256))
        for r in lines:  # fixed horizontal structure
            img[r:r + 2] += 6000
        for r in streak_rows:  # charging streaks
            img[r, 40:] += 9000
        return np.clip(img, 0, 65535).astype(np.uint16)

    def test_random_streaks_count_fixed_lines_do_not(self):
        rng = np.random.default_rng(3)
        lines = list(range(10, 190, 16))
        s1, s2 = (rng.choice(192, 30, replace=False) for _ in range(2))
        a, b = self.frame(1, s1), self.frame(2, s2)
        self.assertGreater(streak_fraction(a), 0.1)
        self.assertGreater(streak_fraction(a, b), 0.06)
        c, d = self.frame(1, lines=lines), self.frame(2, lines=lines)
        self.assertGreater(streak_fraction(c), 0.05)  # one frame cannot tell structure from streaks
        self.assertLess(streak_fraction(c, d), 0.01)
        self.assertEqual(streak_fraction(self.frame(4)), 0.0)

    def test_focus_stays_in_the_wd_window(self):
        s = StageSession(TRUE_FOCUS - 3e-3, stig=(0.0, 0.0), noise=3.0)  # far start, pure noise
        cal = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH)
        r = cal.align_column(s)
        self.assertLessEqual(abs(r.focus_m - s.wd), 1e-3 + 1e-9)


class ApertureField:
    """Image shift = K (ap - ap*) x defocus, as a misaligned aperture does."""

    def __init__(self, ap_opt=(0.23, -0.17), k_px_per_um=0.6):
        rng = np.random.default_rng(5)
        base = ndi.gaussian_filter(rng.normal(0, 1, (400, 500)), 3)
        self.base = ((base - base.min()) / np.ptp(base) * 50000 + 5000).astype(np.uint16)
        self.opt, self.k = ap_opt, k_px_per_um
        self.c = {"focus": 0.01, "apX": 0.0, "apY": 0.0}

    def get(self):
        return dict(self.c)

    def set(self, **c):
        self.c.update(c)

    def shift(self):
        df_um = (self.c["focus"] - 0.01) * 1e6
        ex, ey = self.c["apX"] - self.opt[0], self.c["apY"] - self.opt[1]
        return self.k * df_um * (ex + 0.3 * ey), self.k * df_um * (-0.2 * ex + ey)

    def acquire(self):
        dx, dy = self.shift()
        x0, y0 = int(round(100 + dx)), int(round(100 + dy))
        return self.base[y0:y0 + 192, x0:x0 + 256], dict(self.c)


class ApertureTest(unittest.TestCase):
    def test_wobble_shift_is_removed(self):
        f = ApertureField()
        out = align_aperture(f, wobble_m=60e-6)
        self.assertGreater(np.hypot(*out["shift0_px"]), 10)
        self.assertLess(out["shift_px"], 1.5)
        self.assertAlmostEqual(f.c["apX"], 0.23, delta=0.03)
        self.assertAlmostEqual(f.c["apY"], -0.17, delta=0.03)
        self.assertEqual(f.c["focus"], 0.01)  # focus restored
        self.assertLessEqual(out["frames"], 10)

    def test_aligned_aperture_costs_one_wobble(self):
        f = ApertureField(ap_opt=(0.0, 0.0))
        out = align_aperture(f, wobble_m=60e-6)
        self.assertTrue(out["skipped"])
        self.assertEqual(out["frames"], 2)


class GunTest(unittest.TestCase):
    def test_misaligned_gun_is_aligned_in_one_round(self):
        g = FakeGun()
        self.assertLess(g.readouts()["gunTransmission"], 0.2)
        out = align_gun(g)
        self.assertGreater(g.readouts()["gunTransmission"], 0.999)
        self.assertAlmostEqual(out["T"], g.readouts()["gunTransmission"], places=9)
        self.assertLessEqual(g.writes, 12)

    def test_watchdog_realigns_a_rewritten_gun(self):
        # Practice run: the gun controls were rewritten mid-alignment (T 1.000 -> 0.059, noise frames).
        out = {}
        for watch in (False, True):
            s = GunStageSession(TRUE_FOCUS - 120e-6, stig=(0.2, 0.1), rewrite_at=4)
            cal = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH,
                                     gun_watch_max=3 if watch else 0)
            out[watch] = (cal.align_column(s), cal, s)
        r, cal, s = out[True]
        steps = [p for p in cal.last_result.prep if p.get("step") == "align_gun"]
        self.assertEqual(len(steps), 2)  # at the start, then once by the watchdog
        self.assertIn("watchdog at frame 4", steps[1]["trigger"])
        self.assertGreater(gun_t(s.c, s.opt), 0.999)
        self.assertEqual(cal.last_result.status, "ready")
        self.assertLess(abs(r.focus_m - TRUE_FOCUS), 12e-6)
        self.assertLess(gun_t(out[False][2].c, s.opt), 0.1)  # without it the gun stays rewritten

    def test_aligned_gun_is_left_alone(self):
        g = FakeGun(opt=(0.0, 0.01, 0.0, 0.0))
        out = align_gun(g)
        self.assertTrue(out["skipped"])
        self.assertEqual(g.writes, 0)



class StreakySession(StageSession):
    """StageSession whose frames carry random charging streaks (rows that change every frame), as on
    the practice cone-angle start position, which low vacuum did not cure."""

    def __init__(self, *a, streaks=True, **kw):
        super().__init__(*a, **kw)
        self.streaks, self.rng = streaks, np.random.default_rng(11)

    def readouts(self):
        return {**super().readouts(), "charging": True}

    def acquire(self):
        img, ro = super().acquire()
        if self.streaks:
            img = img.astype(float)
            rows = self.rng.choice(img.shape[0], int(0.2 * img.shape[0]), replace=False)
            img[rows, img.shape[1] // 6:] += 0.12 * 65535
            img = np.clip(img, 0, 65535).astype(np.uint16)
        return img, ro


class ChargingChamber(StageSession):
    """Uncoated and charging: featureless frames that the guard does not flag (not clipped, no streaks;
    sandbox insect from 1.4 to 1.9 mm) until the specimen is coated (vent, coat, pump, beam on), then a
    normal field."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.t, self.vac, self.coat, self.beam, self.pending = 0.0, "vac", "none", True, None
        self.flat_rng = np.random.default_rng(2)

    def acquire(self):
        img, ro = super().acquire()
        if self.coat == "none":
            img = np.clip(self.flat_rng.normal(0.5, 0.02, img.shape) * 65535, 0, 65535).astype(np.uint16)
        return img, ro

    def readouts(self):
        return {**super().readouts(), "t": self.t, "vacuum": self.vac, "coat": self.coat, "beam": self.beam,
                "charging": self.coat == "none", "lowVac": False}

    def act(self, name):
        if name == "vent":
            self.pending, self.beam = ("vented", self.t + 3.0), False
        elif name == "pump":
            self.pending = ("vac", self.t + 7.0)
        elif name == "beamOn":
            self.beam = self.vac == "vac"

    def set(self, **c):
        if "coat" in c:
            self.coat = c.pop("coat")
        super().set(**c)

    def wait(self, s):
        self.t += s
        if self.pending and self.t >= self.pending[1] - 1e-9:
            self.vac, self.pending = self.pending[0], None
        return {"readouts": self.readouts()}



class Busy(Exception):
    """Like semtwin.TwinError for HTTP 503 (LiveAlignmentSession._call retries on `status`)."""
    status, retry_after = 503, 0.0


class BusyChamber(ChargingChamber):
    """ChargingChamber whose chamber actions can fail (`fail`: action -> errors raised in order), whose
    coat can be locked, and which models low vacuum (sandbox pic t1: a 503 after the coat)."""

    def __init__(self, *a, fail=None, locked=False, **kw):
        super().__init__(*a, **kw)
        self.fail = {k: list(v) for k, v in (fail or {}).items()}
        self.locked, self.low = locked, False

    def act(self, name):
        if self.fail.get(name):
            raise self.fail[name].pop(0)
        super().act(name)

    def set(self, **c):
        if "coat" in c and self.locked:
            raise ValueError("Instrument refused {'coat': 'locked'}")
        if "lowVac" in c:
            self.low = bool(c.pop("lowVac"))
            c.pop("pres", None)
            c.pop("detector", None)
        super().set(**c)

    def readouts(self):
        return {**super().readouts(), "lowVac": self.low, "pressure": 60.0 if self.low else 0.0}


class RetryingBusyChamber(BusyChamber):
    """With LiveAlignmentSession's retry on 503."""

    def _call(self, fn, *a, **kw):
        for attempt in range(4):
            try:
                return fn(*a, **kw)
            except Busy:
                if attempt == 3:
                    raise


class RemedyErrorTest(unittest.TestCase):
    """v2.2.1: an error during the coat is not a refusal."""

    def remedy(self, ch):
        from sem_defect_hunt.specimen_prep import PrepLog, apply_remedy
        log = PrepLog()
        out = apply_remedy(ch, log=log)
        return out, [p.get("step") for p in log.steps], log.steps

    def test_busy_chamber_action_is_retried(self):
        ch = RetryingBusyChamber(TRUE_FOCUS, stig=(0.0, 0.0), mag=2000, fail={"pump": [Busy("503: server busy")]})
        out, steps, log = self.remedy(ch)
        self.assertEqual(out, "coated")
        self.assertFalse(any("error" in p for p in log))
        self.assertEqual((ch.coat, ch.vac, ch.beam, ch.low), ("au", "vac", True, False))

    def test_error_after_the_coat_finishes_the_cycle(self):
        ch = BusyChamber(TRUE_FOCUS, stig=(0.0, 0.0), mag=2000, fail={"pump": [Busy("503: server busy")]})
        out, steps, log = self.remedy(ch)
        self.assertEqual(out, "coated")
        self.assertIn("restore_column", steps)
        self.assertNotIn("low_vacuum", steps)
        self.assertEqual((ch.coat, ch.vac, ch.beam, ch.low), ("au", "vac", True, False))

    def test_refused_coat_falls_back_to_low_vacuum(self):
        ch = BusyChamber(TRUE_FOCUS, stig=(0.0, 0.0), mag=2000, locked=True)
        out, steps, log = self.remedy(ch)
        self.assertEqual(out, "low_vacuum")
        self.assertEqual((ch.coat, ch.vac, ch.beam, ch.low), ("none", "vac", True, True))

class StreakGateTest(unittest.TestCase):
    """v2.2.1: no "ready" on streak frames; remedy and a second pass when the first pass fails on an
    uncoated, charging specimen."""

    def test_streak_frames_are_not_ready(self):
        s = StreakySession(TRUE_FOCUS + 60e-6, stig=(0.0, 0.0), mag=2000)
        r = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH)
        r.align_column(s)
        self.assertEqual(r.last_result.status, "hold_charging_streaks")
        self.assertTrue(any(p.get("step") == "streak_gate" and p["streaky"] for p in r.last_result.prep))

    def test_clean_frames_cost_no_extra_frame(self):
        s = StreakySession(TRUE_FOCUS + 60e-6, stig=(0.0, 0.0), mag=2000, streaks=False)
        r = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH)
        r.align_column(s)
        self.assertEqual(r.last_result.status, "ready")
        self.assertFalse(any(p.get("step") == "streak_gate" for p in r.last_result.prep))

    def test_remedy_retry_after_a_failed_first_pass(self):
        s = ChargingChamber(TRUE_FOCUS + 120e-6, stig=(0.0, 0.0), mag=2000)
        r = PreparedCalibrator(find_patch=False, lfa_model=SYNTH)
        out = r.align_column(s)
        steps = [p.get("step") for p in r.last_result.prep]
        self.assertIn("remedy_retry", steps)
        self.assertEqual(s.coat, "au")
        self.assertEqual(r.last_result.status, "ready")
        self.assertLess(abs(out.focus_m - TRUE_FOCUS), 20e-6)

    def test_retry_can_be_switched_off(self):
        s = ChargingChamber(TRUE_FOCUS + 120e-6, stig=(0.0, 0.0), mag=2000)
        r = PreparedCalibrator(find_patch=False, lfa_model=SYNTH, retry_remedy=False)
        r.align_column(s)
        self.assertEqual(s.coat, "none")
        self.assertNotIn("remedy_retry", [p.get("step") for p in r.last_result.prep])
