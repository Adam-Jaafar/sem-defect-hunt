"""Offline tests of lab.recog. No server, no key. Tests on real sandbox frames are skipped when the frames
are not on this machine (NJ_DATA, default ~/nano_jacket)."""

from __future__ import annotations

import json
import math
import os
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from lab.recog.cone import (cone_angle, fall_widths, halfwidth_fit, lattice_contrast, lattice_period, pillar_profile, radial_profile,
                             render_pillar, ring_width, row_halfwidths)
from lab.recog.core import as_float, native_step, phase_shift, stage_delta, xcorr_shift, xcorr_shift_info
from lab.recog.golden import GoldenDetector
from lab.recog.particle import EDGE_TO_TRUE, find_particles, measure_particle, particle_size, pick_large_particle
from lab.recog.reference import Atlas, Tile
from lab.recog.square import measure_square, render_lattice_patch

ROOT = Path(os.environ.get("NJ_DATA", str(Path.home() / "nano_jacket")))
MEMS = ROOT / "data" / "live_captures" / "mems"
PROBE = ROOT / "results" / "start_probe" / "frames" / "mems"
HAVE_MEMS = (MEMS / "meta.json").exists()
HAVE_PROBE = (PROBE / "meta.json").exists()
ASIC = ROOT / "data" / "live_captures_fable" / "01_overview" / "asic_s731"
HAVE_ASIC = (ASIC / "meta.json").exists()
SOI = ROOT / "data" / "live_captures_fable" / "01_overview" / "soimems_s731"      # seed 731, hunt settings of the particle hunts
HAVE_SOI = (SOI / "meta.json").exists()
MEMS7 = ROOT / "data" / "live_captures_fable" / "01_overview" / "mems_s7"      # seed 7 at the hunt start settings
HAVE_MEMS7 = (MEMS7 / "meta.json").exists()
# first 800x frame of the flat film square of the metalens, taken by a team member in a practice run
# (branch olivia/metrology, metrology/images/unetched_un_a.png), copied to the work folder
METALENS_FRAME = ROOT / "fable" / "work" / "olivia" / "unetched_un_a.png"


def _png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path))


def _meta(d: Path) -> dict:
    return {f["file"]: f for f in json.loads((d / "meta.json").read_text())["frames"]}


def _disc(shape, u, v, d_px, blur=1.2, noise=0.05, bg=0.2, hi=0.9, seed=0):
    ss = 4
    H, W = shape
    yy, xx = (np.mgrid[: H * ss, : W * ss] + 0.5) / ss - 0.5
    m = ((xx - u) ** 2 + (yy - v) ** 2 <= (0.5 * d_px) ** 2).reshape(H, ss, W, ss).mean(axis=(1, 3))
    a = bg + (hi - bg) * ndi.gaussian_filter(m, blur)
    return np.clip(a + np.random.default_rng(seed).normal(0, noise, a.shape), 0, 1).astype(np.float32)


class Core(unittest.TestCase):
    def test_stage_delta_centres(self):
        self.assertEqual(stage_delta(511.5, 383.5, 1e-7), (0.0, 0.0))
        dx, dy = stage_delta(611.5, 283.5, 1e-7)
        self.assertAlmostEqual(dx, -1e-5)
        self.assertAlmostEqual(dy, 1e-5)

    def test_native_step(self):
        a = np.random.default_rng(0).random((384, 512)).astype(np.float32)
        self.assertEqual(native_step(np.repeat(np.repeat(a, 2, 0), 2, 1)), 2)
        self.assertEqual(native_step(np.random.default_rng(1).random((768, 1024))), 1)

    def test_shift_estimators(self):
        rng = np.random.default_rng(3)
        a = ndi.gaussian_filter(rng.random((256, 320)), 3.0)
        b = ndi.shift(a, (7.0, -11.0), order=1, mode="wrap")
        for f in (phase_shift, xcorr_shift):
            du, dv, _ = f(a, b, max_shift=40)
            self.assertAlmostEqual(du, -11.0, delta=0.3)
            self.assertAlmostEqual(dv, 7.0, delta=0.3)


class Registration(unittest.TestCase):
    def _noise(self, rng):
        return rng.normal(0, 0.07, (384, 512))

    def test_axis_without_structure_is_flagged(self):
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:384, :512]
        line = 0.3 + 0.4 * ((xx > 250) & (xx < 262))                  # one line along Y
        r = xcorr_shift_info(line + self._noise(rng), np.roll(line, 4, 1) + self._noise(rng), max_shift=30)
        self.assertAlmostEqual(r["du"], 4.0, delta=0.3)
        self.assertTrue(r["ok_u"])
        self.assertFalse(r["det_v"])                                  # Y is not constrained

    def test_periodic_pattern_is_flagged(self):
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[:384, :512]
        g = 0.3 + 0.4 * ((xx // 6) % 2)                               # lines along Y, pitch 12 px
        r = xcorr_shift_info(g + self._noise(rng), np.roll(g, 2, 1) + self._noise(rng), max_shift=30)
        self.assertAlmostEqual(r["du"], 2.0, delta=0.3)               # the maximum nearest to zero
        self.assertTrue(r["det_u"])
        self.assertFalse(r["ok_u"])                                   # known only modulo the pitch
        self.assertGreater(r["alias_u"], 0.9)

    def test_no_structure(self):
        rng = np.random.default_rng(2)
        r = xcorr_shift_info(0.3 + self._noise(rng), 0.3 + self._noise(rng), max_shift=30)
        self.assertFalse(r["det_u"] or r["det_v"])


class Square(unittest.TestCase):
    def test_film_side(self):
        for k, (side, film) in enumerate(((6e-6, 0.6), (12e-6, 0.35), (25e-6, 0.6))):
            px = side / 400
            rng = np.random.default_rng(10 + k)
            img = render_lattice_patch((768, 1024), px, side, centre=(530.0, 370.0), noise=0.08,
                                       levels=(0.2, 0.65, film), rng=rng, lattice_phase=(0.3, 0.7))
            m = measure_square(img, px)
            self.assertTrue(m.ok, m.reason)
            self.assertLess(abs(m.value / side - 1.0), 0.01)
            self.assertLess(math.hypot(m.info["u"] - 530.0, m.info["v"] - 370.0), 2.0)
            self.assertAlmostEqual(m.info["pitch_m"], 0.34e-6, delta=0.02e-6)

    def test_no_patch(self):
        img = render_lattice_patch((768, 1024), 12e-6 / 400, 0.0, noise=0.08)
        self.assertFalse(measure_square(img, 12e-6 / 400).ok)

    @staticmethod
    def _level_square(side_px, u0, v0, rng, shear=0.0, stretch=1.0, sign=1):
        """Uniform square on a uniform background, as the flat film at a magnification that does not resolve
        the pillars: blurred edges, noise, bright scan lines over the full width, a brighter bar below.
        ``shear``: columns per row; ``stretch``: factor along the slow scan axis (both as charging gives)."""
        vv, uu = np.mgrid[0:768, 0:1024].astype(np.float32)
        x = uu - u0 - shear * (vv - v0)
        y = (vv - v0) / stretch
        inside = np.clip(side_px / 2 + 0.5 - np.abs(x), 0, 1) * np.clip(side_px / 2 + 0.5 - np.abs(y), 0, 1)
        a = 0.55 + sign * 0.28 * ndi.gaussian_filter(inside, 1.5)
        a[700:] = 0.72
        for r in rng.integers(0, 700, 40):
            a[r:r + int(rng.integers(1, 4))] += 0.06
        return np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)

    def test_level_square(self):
        # pixel 155 nm (800x): the pillars of 0.34 um pitch are not resolved
        from lab.recog.square import measure_square_level

        px = 0.127 / 800 / 1024
        rng = np.random.default_rng(21)
        for side_px, shear, stretch, sign in ((147.0, 0.0, 1.0, 1), (146.4, 0.065, 1.10, 1), (80.3, 0.03, 0.9, -1), (301.5, 0.0, 1.05, 1)):
            img = self._level_square(side_px, 530.0, 360.0, rng, shear, stretch, sign)
            m = measure_square(img, px)
            self.assertTrue(m.ok, (side_px, m.reason))
            self.assertEqual(m.info["mode"], "level")
            self.assertLess(abs(m.value / (side_px * px) - 1.0), 0.005, side_px)       # the fast scan axis is the answer
            self.assertAlmostEqual(m.info["height_m"] / (side_px * px), stretch, delta=0.02)
            self.assertLess(math.hypot(m.info["u"] - 530.0, m.info["v"] - 360.0), 2.0)
            self.assertEqual(m.info["sign"], sign)
        self.assertFalse(measure_square_level(np.clip(0.55 + rng.normal(0, 0.03, (768, 1024)), 0, 1).astype(np.float32), px).ok)

    @unittest.skipUnless(METALENS_FRAME.exists(), "real metalens frame not on this machine")
    def test_level_square_real(self):
        # first frame at 800x of the flat film square in a practice run of a team member; the answer the
        # server accepted there (3 % tolerance) was 22.77 um, from the fast scan axis. The slow axis reads
        # 25 um in this frame.
        img = _png(METALENS_FRAME)
        m = measure_square(img, 0.127 / 800 / 1024)
        self.assertTrue(m.ok, m.reason)
        self.assertAlmostEqual(m.value, 22.77e-6, delta=0.1e-6)
        self.assertGreater(m.info["slow_axis_disagreement"], 0.05)


class ParticleSynthetic(unittest.TestCase):
    def test_diameter_and_centre(self):
        px = 0.1e-6
        for k, d_px in enumerate((24.0, 60.0, 150.0)):
            u, v = 500.3 + 7 * k, 390.6 - 5 * k
            m = measure_particle(_disc((768, 1024), u, v, d_px, seed=k), px, search_px=120)
            self.assertTrue(m.ok, m.reason)
            self.assertLess(abs(m.value / (d_px * px) - 1.0), 0.02)
            self.assertLess(math.hypot(m.info["u"] - u, m.info["v"] - v), 0.5)

    def test_particle_size_is_the_edge_over_the_detector_factor(self):
        # A hard disc: its steepest fall is at its outline, so the edge diameter is the disc diameter and the
        # result is that diameter divided by the factor of the detector.
        px = 0.1e-6
        for det in ("bse", "etd"):
            for k, d_px in enumerate((30.0, 90.0)):
                m = particle_size(_disc((768, 1024), 480.4, 400.7, d_px, seed=k), px, det, search_px=120)
                self.assertTrue(m.ok, m.reason)
                self.assertLess(abs(m.value * EDGE_TO_TRUE[det] / (d_px * px) - 1.0), 0.01)
                self.assertEqual(m.info["detector"], det)
                self.assertLess(m.sigma_rel, 0.015)

    def test_particle_size_of_a_sphere_darkening_towards_the_rim(self):
        # Backscattered electron shading: bright in the middle, falling to the background at the outline.
        # The half-level diameter reads low; the steepest fall stays at the outline.
        H, W, d_px, px = 768, 1024, 120.0, 0.05e-6
        ss = 4
        yy, xx = (np.mgrid[: H * ss, : W * ss] + 0.5) / ss - 0.5
        rho = np.hypot(xx - 515.2, yy - 380.9) / (0.5 * d_px)
        body = np.where(rho < 1.0, np.sqrt(np.clip(1.0 - rho ** 2, 0.0, 1.0)) ** 0.7, 0.0)
        a = 0.2 + 0.65 * body.reshape(H, ss, W, ss).mean(axis=(1, 3)) + 0.05 * (rho < 1.0).reshape(H, ss, W, ss).mean(axis=(1, 3))
        a = ndi.gaussian_filter(a, 1.2) + np.random.default_rng(3).normal(0, 0.03, (H, W))
        a = np.clip(a, 0, 1).astype(np.float32)
        half = measure_particle(a, px, search_px=150)
        self.assertLess(half.value / (d_px * px), 0.95)
        m = particle_size(a, px, "bse", search_px=150)
        self.assertTrue(m.ok, m.reason)
        self.assertLess(abs(m.value * EDGE_TO_TRUE["bse"] / (d_px * px) - 1.0), 0.015)
        self.assertAlmostEqual(m.info["diameter_half_level_m"], half.value)

    def test_particle_size_rejects_defocus_and_the_border(self):
        m = particle_size(_disc((768, 1024), 512, 384, 40.0, blur=14.0), 1e-7)
        self.assertFalse(m.ok)
        self.assertEqual(m.reason, "not_sharp")
        m = particle_size(_disc((768, 1024), 1010, 384, 40.0), 1e-7, centre=(1010, 384))
        self.assertFalse(m.ok)
        self.assertEqual(m.reason, "touches_border")

    def test_defocused_is_rejected(self):
        m = measure_particle(_disc((768, 1024), 512, 384, 40.0, blur=14.0), 1e-7)
        self.assertFalse(m.ok)
        self.assertEqual(m.reason, "not_sharp")

    def test_find_lone_small_particle(self):
        # The particle is the only bright object and covers 0.03 % of the frame (20 um sphere at 100x).
        for k, d_px in enumerate((6.0, 10.0, 16.0, 24.0)):
            u, v = 700.3 - 90 * k, 200.6 + 100 * k
            a = _disc((768, 1024), u, v, d_px, blur=0.8, seed=10 + k)
            c = [q for q in find_particles(a, 1.24e-6) if q.kind == "particle"]
            self.assertEqual(len(c), 1, d_px)
            self.assertLess(math.hypot(c[0].u - u, c[0].v - v), 1.0)
            self.assertAlmostEqual(c[0].size_m / 1.24e-6, d_px, delta=0.2 * d_px + 1.0)

    def test_find_nothing_in_noise(self):
        for seed in range(5):
            a = _disc((768, 1024), 500, 400, 0.0, seed=seed)                # no object at all
            self.assertEqual(find_particles(a, 1.24e-6), [])
            self.assertEqual(find_particles(a, 0.4e-6), [])

    def test_find_rejects_squares(self):
        a = _disc((768, 1024), 300, 300, 50.0, seed=5)
        a[500:560, 600:660] = 0.9                                    # a pad
        a[100:104, 100:900] = 0.9                                    # a line
        c = [q for q in find_particles(a, 0.4e-6, d_range_m=(5e-6, 60e-6)) if q.kind == "particle" and q.score > 0.5]
        self.assertEqual(len(c), 1)
        self.assertLess(math.hypot(c[0].u - 300, c[0].v - 300), 1.5)


@unittest.skipUnless(HAVE_MEMS, "real mems frames not on this machine")
class ParticleReal(unittest.TestCase):
    @unittest.skipUnless(HAVE_MEMS7, "frames at the hunt start settings not on this machine")
    def test_rim_saturated_sphere_at_hunt_settings(self):
        # Secondary electron image, contrast 60, brightness 11: the rim of this 25 um sphere saturates and
        # its body stays below half of the rim level. The same sphere at 5 kV and spot 3 must agree.
        meta = _meta(MEMS7)
        out = []
        for name in ("004_hunt_etd_m300_x+400_y-450.png", "030_etd_m300_x+400_y-400.png"):
            f = meta[name]
            c, px = f["controls"], float(f["readouts"]["pixel"])
            u = (1024 - 1) / 2 + (c["stageX"] - 291.4e-6) / px
            v = (768 - 1) / 2 + (c["stageY"] + 534.4e-6) / px
            m = measure_particle(_png(MEMS7 / name), px, (u, v))
            self.assertTrue(m.ok, m.reason)
            self.assertTrue(m.info["rim_capped"])
            self.assertAlmostEqual(m.info["diameter_edge_m"], m.value, delta=0.03 * m.value)
            out.append(m.value)
        self.assertAlmostEqual(out[0] * 1e6, 25.4, delta=0.6)
        self.assertAlmostEqual(out[0], out[1], delta=0.02 * out[0])

    @unittest.skipUnless(HAVE_MEMS7, "frames at the hunt start settings not on this machine")
    def test_backscattered_frames_at_hunt_settings(self):
        # Gold sets the brightest level of these frames; the spheres are darker and darken towards the rim.
        # With the single level 0.6 neither frame gave a candidate.
        meta = _meta(MEMS7)
        want = {"017_hunt_bse_m300_x+400_y-450.png": [(291.4, -534.4, 25.4), (486.6, -409.4, 26.3)],
                "026_hunt_bse_m300_x+400_y+450.png": [(329.1, 529.6, 17.3), (395.8, 449.8, 11.0)]}
        for name, spheres in want.items():
            f = meta[name]
            c, px = f["controls"], float(f["readouts"]["pixel"])
            cands = [q for q in find_particles(_png(MEMS7 / name), px) if q.kind == "particle"]
            for x, y, d in spheres:
                hit = [q for q in cands if math.hypot(c["stageX"] + q.dx_m - x * 1e-6, c["stageY"] + q.dy_m - y * 1e-6) < 2e-6]
                self.assertEqual(len(hit), 1, (name, x, y))
                self.assertAlmostEqual(hit[0].size_m * 1e6, d, delta=0.12 * d)

    @unittest.skipUnless(HAVE_MEMS7, "frames at the hunt start settings not on this machine")
    def test_lone_real_sphere_at_low_magnification(self):
        # A real sphere (backscattered and secondary electron frames at the hunt start settings) set into a
        # frame tiled from real substrate of the same frame, then binned 3 x 3: about 100x, the sphere is
        # 10 pixels across and nothing else in the frame is bright.
        meta = _meta(MEMS7)
        for name in ("017_hunt_bse_m300_x+400_y-450.png", "004_hunt_etd_m300_x+400_y-450.png"):
            f = meta[name]
            c, px = f["controls"], float(f["readouts"]["pixel"])
            a = _png(MEMS7 / name).astype(np.float32) / 65535.0
            u = int(round((1024 - 1) / 2 + (c["stageX"] - 291.4e-6) / px))
            v = int(round((768 - 1) / 2 + (c["stageY"] + 534.4e-6) / px))
            sub = a[v + 70:v + 170, u - 250:u - 50]                          # bare substrate left of and below it
            self.assertLess(float(ndi.uniform_filter(sub, 7).max() - np.median(sub)), 0.2, "substrate patch is not bare")
            big = np.tile(sub, (24, 16))[:2304, :3072].copy()
            big[1000:1140, 2000:2140] = a[v - 70:v + 70, u - 70:u + 70]
            low = big.reshape(768, 3, 1024, 3).mean(axis=(1, 3))
            cands = [q for q in find_particles(low, 3 * px) if q.kind == "particle"]
            self.assertGreaterEqual(len(cands), 1, name)
            self.assertLess(math.hypot(cands[0].u - 2069.5 / 3, cands[0].v - 1069.5 / 3), 2.0, name)
            # survey size only: at 10 pixels across the threshold blob of the limb-darkened backscattered
            # image reads about 4 um (3 pixels) small; the diameter comes from measure_particle after the zoom
            self.assertAlmostEqual(cands[0].size_m * 1e6, 25.4, delta=5.5, msg=name)

    @unittest.skipUnless(HAVE_MEMS7, "frames at the hunt start settings not on this machine")
    def test_same_sphere_both_detectors(self):
        # Centre agrees to 0.3 um between the two detectors at 300x (pixel 0.41 um). The half-level diameter
        # of the backscattered electron image is smaller (limb darkening); the steepest-fall diameter is
        # closer. Recorded here so that a change of either estimate is noticed.
        meta = _meta(MEMS7)
        res = {}
        for name in ("008_hunt_etd_m300_x-400_y+150.png", "021_hunt_bse_m300_x-400_y+150.png"):
            f = meta[name]
            c, px = f["controls"], float(f["readouts"]["pixel"])
            u = (1024 - 1) / 2 + (c["stageX"] + 202.2e-6) / px
            v = (768 - 1) / 2 + (c["stageY"] - 63.1e-6) / px
            m = measure_particle(_png(MEMS7 / name), px, (u, v))
            self.assertTrue(m.ok, m.reason)
            res[c["detector"]] = (m, c["stageX"] + m.info["dx_m"], c["stageY"] + m.info["dy_m"])
        (me, xe, ye), (mb, xb, yb) = res["etd"], res["bse"]
        self.assertLess(math.hypot(xe - xb, ye - yb), 0.3e-6)
        self.assertLess(mb.value, me.value)
        self.assertGreater(mb.value, 0.90 * me.value)
        self.assertLess(abs(mb.info["diameter_edge_m"] - me.info["diameter_edge_m"]), 0.06 * me.value)

    def test_backscattered_overview(self):
        meta = _meta(MEMS)
        f = meta["066_cap_m150_bse_focused.png"]
        px = float(f["readouts"]["pixel"])
        img = _png(MEMS / f["file"])
        good = [q for q in find_particles(img, px) if q.kind == "particle" and q.score > 0.8]
        self.assertEqual(len(good), 2)
        self.assertEqual(pick_large_particle(good)[1], "ambiguous")    # 23.6 and 21.7 um: no clear largest
        d = sorted(measure_particle(img, px, (q.u, q.v), search_px=40).value * 1e6 for q in good)
        self.assertAlmostEqual(d[0], 21.7, delta=0.4)                  # the one beside a gold line
        self.assertAlmostEqual(d[1], 23.6, delta=0.4)

    def test_no_particle_in_zoomed_frames(self):
        meta = _meta(MEMS)
        for n in ("070_cap_m500_bse_focused.png", "078_cap_m5000_bse_focused.png"):
            f = meta[n]
            c = [q for q in find_particles(_png(MEMS / n), float(f["readouts"]["pixel"])) if q.kind == "particle" and q.score > 0.5]
            self.assertEqual(c, [], n)


@unittest.skipUnless(HAVE_MEMS, "real mems frames not on this machine")
class GoldenReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = _meta(MEMS)
        cls.atlas = Atlas.from_dir(MEMS, select=lambda f: "mosaic" in f["file"] and int(f["file"][:3]) >= 8)
        f = cls.meta["004_mosaic_r1c0.png"]
        cls.frame = as_float(_png(MEMS / f["file"]))
        cls.x, cls.y, cls.px = f["controls"]["stageX"], f["controls"]["stageY"], float(f["readouts"]["pixel"])

    def test_identical_frame_gives_nothing(self):
        # Plumbing only: frames 004 and 011 are the same state, and the simulator then returns the same bytes.
        hit, _ = GoldenDetector(self.atlas).detect(self.frame, 300, self.x, self.y, pixel_m=self.px)
        self.assertEqual(hit.method, "nothing_found")
        self.assertEqual(hit.snr, 0.0)
        self.assertGreater(hit.corr, 0.8)

    def test_independent_noise_overlap_strip(self):
        # Neighbouring tiles overlap by 23 um: same place, same settings, different frames (different noise).
        from lab.recog.reference import diff_candidates, golden_diff

        a, b = self.meta["008_mosaic_r0c0.png"], self.meta["009_mosaic_r0c1.png"]
        live = as_float(_png(MEMS / a["file"]))
        ref, valid, _ = Atlas.from_dir(MEMS, select=lambda f: f["file"] == b["file"]).render(
            a["controls"]["stageX"], a["controls"]["stageY"], self.px, min_cover=0.01)
        d = golden_diff(live, ref, valid, max_shift=3)
        z = d.resid[d.valid & d.flat & d.noisy]
        self.assertGreater(z.size, 20000)
        self.assertAlmostEqual(float(z.std()), 1.0, delta=0.15)          # noise scale is calibrated
        for sign in ("pos", "neg"):
            self.assertEqual(diff_candidates(d, self.px, sign, size_m=1e-6, thresh=4.5), [], sign)
        # a 2.5 um bright particle drawn into the strip is found
        ys, xs = np.nonzero(ndi.binary_erosion(d.valid, iterations=14))
        u, v = float(xs[len(xs) // 2]), float(ys[len(ys) // 2])
        yy, xx = np.mgrid[:768, :1024]
        m = ndi.gaussian_filter(((xx - u) ** 2 + (yy - v) ** 2 <= (1.25e-6 / self.px) ** 2).astype(np.float32), 0.7)
        d2 = golden_diff(live + m * (float(np.percentile(live, 99.5)) - ndi.gaussian_filter(live, 2.0)), ref, valid, max_shift=3)
        c = diff_candidates(d2, self.px, "pos", size_m=1e-6, thresh=4.5)
        self.assertTrue(c and math.hypot(c[0]["u"] - u, c[0]["v"] - v) < 2.0)

    def test_positions(self):
        p = self.atlas.positions()
        self.assertEqual(len(p), 9)
        self.assertAlmostEqual(p[0][2], 300.0, delta=0.5)

    def test_injected_particle_is_found(self):
        a = self.frame.copy()
        u, v, d = 640.0, 300.0, 2.5e-6 / self.px
        yy, xx = np.mgrid[:768, :1024]
        m = ndi.gaussian_filter(((xx - u) ** 2 + (yy - v) ** 2 <= (0.5 * d) ** 2).astype(np.float32), 0.7)
        a = a + m * (float(np.percentile(a, 99.5)) - ndi.gaussian_filter(a, 2.0))
        hit, _ = GoldenDetector(self.atlas, sign="pos").detect(a, 300, self.x, self.y, pixel_m=self.px)
        self.assertEqual(hit.method, "golden_diff")
        self.assertEqual(hit.sign, "brighter")
        self.assertGreater(hit.snr, 8.0)
        self.assertLess(math.hypot(hit.u - u, hit.v - v), 1.5)
        self.assertAlmostEqual(hit.delta_stage_x_m, -(u - 511.5) * self.px, delta=1.5 * self.px)

    def test_stage_error_is_reported(self):
        # the policy believes the stage is 6 um further in X than it is: the registration reports it
        hit, _ = GoldenDetector(self.atlas).detect(self.frame, 300, self.x + 6e-6, self.y, pixel_m=self.px)
        self.assertGreater(hit.corr, 0.8)
        self.assertAlmostEqual(hit.shift_m[0], -6e-6, delta=0.3e-6)
        self.assertAlmostEqual(hit.shift_m[1], 0.0, delta=0.3e-6)

    def test_locate_in_zoom_absorbs_stage_error(self):
        # 500x frame (068) as survey, 1500x frame (072) as zoom, same stage position, independent noise.
        from lab.recog.reference import locate_in_zoom

        s, z = self.meta["068_cap_m500_etd_focused.png"], self.meta["072_cap_m1500_etd_focused.png"]
        sv, zm = _png(MEMS / s["file"]), _png(MEMS / z["file"])
        ps, pz = float(s["readouts"]["pixel"]), float(z["readouts"]["pixel"])
        xy = (s["controls"]["stageX"], s["controls"]["stageY"])
        cand = (540.0, 400.0)
        base = locate_in_zoom(zm, pz, xy, sv, ps, xy, cand)
        self.assertTrue(base["det"][0])                       # 072 has lines along Y only: X is constrained
        self.assertLess(abs(base["shift_px"][0]), 1.5)        # same position: almost no offset
        # if the zoom frame is believed to be 1.5 um away in X from where it is, the result must not move
        wrong = locate_in_zoom(zm, pz, (xy[0] + 1.5e-6, xy[1]), sv, ps, xy, cand)
        self.assertAlmostEqual(wrong["u"], base["u"], delta=1.5)
        self.assertAlmostEqual(wrong["shift_px"][0] - base["shift_px"][0], -1.5e-6 / pz, delta=1.5)

    def test_locate_in_zoom_rejects_weak_registration(self):
        # 1500x focused survey (072) against a 15000x frame 300 um out of focus (081): the correlation
        # maximum is 52 pixels off and has ncc 0.13; it must not be used.
        from lab.recog.reference import locate_in_zoom

        s, z = self.meta["072_cap_m1500_etd_focused.png"], self.meta["081_cap_m15000_etd_defocus300um.png"]
        ps, pz = float(s["readouts"]["pixel"]), float(z["readouts"]["pixel"])
        xy = (s["controls"]["stageX"], s["controls"]["stageY"])
        r = locate_in_zoom(_png(MEMS / z["file"]), pz, xy, _png(MEMS / s["file"]), ps, xy, (540.0, 400.0))
        self.assertLess(r["ncc"], 0.3)
        self.assertEqual(r["det"], (False, False))
        self.assertEqual(r["shift_px"], (0.0, 0.0))

    def test_defocused_frame_is_displaced(self):
        # 500x, same stage position, working distance +300 um: the image moves by about (+1.1, -0.9) um.
        # A position must therefore be read from a focused frame.
        from lab.recog.core import destreak, native_step, xcorr_shift_info
        from lab.recog.reference import _edges

        f, d = self.meta["068_cap_m500_etd_focused.png"], self.meta["069_cap_m500_etd_defocus300um.png"]
        px = float(f["readouts"]["pixel"])
        a, b = as_float(_png(MEMS / f["file"])), as_float(_png(MEMS / d["file"]))
        a, b = destreak(a, native_step(a)), destreak(b, native_step(b))
        r = xcorr_shift_info(_edges(a, 4.0), _edges(b, 4.0), max_shift=60, probe=6)
        self.assertGreater(r["ncc"], 0.7)
        self.assertGreater(math.hypot(r["du"], r["dv"]) * px, 0.8e-6)
        self.assertLess(math.hypot(r["du"], r["dv"]) * px, 2.0e-6)

    def test_no_reference(self):
        hit, res = GoldenDetector(Atlas([])).detect(self.frame, 300, self.x, self.y)
        self.assertEqual(hit.method, "no_reference")
        self.assertIsNone(res)


@unittest.skipUnless(HAVE_MEMS and HAVE_PROBE, "real frames of two seeds not on this machine")
class SeedInvariance(unittest.TestCase):
    def test_layout_same_for_two_seeds(self):
        from lab.recog.core import destreak
        from lab.recog.reference import _edges

        atlas = Atlas.from_dir(MEMS, select=lambda f: "mosaic" in f["file"] and int(f["file"][:3]) >= 8)
        f = _meta(PROBE)["004_hunt-particle-find_auto.png"]              # seed 7, rot 2.94 rad, levelled
        c, px = f["controls"], float(f["readouts"]["pixel"])
        a = as_float(_png(PROBE / f["file"]))
        a = destreak(a, native_step(a))
        ref, valid, tile = atlas.render(c["stageX"], c["stageY"], px, max_ratio=12.0)
        s = 0.6 * tile.pixel / px
        du, dv, ncc = xcorr_shift(_edges(ref, s), _edges(a, s), max_shift=80)
        self.assertGreater(ncc, 0.5)
        self.assertLess(math.hypot(du, dv) * px, 1.0e-6)


class ExcludeMask(unittest.TestCase):
    def test_synthetic_layout_is_masked_particle_is_not(self):
        from lab.recog.reference import Tile, exclude_from_atlas

        px = 0.4e-6
        rng = np.random.default_rng(1)
        def layout(seed):
            a = 0.2 + rng.normal(0, 0.03, (768, 1024)).astype(np.float32)
            yy, xx = np.mgrid[:768, :1024]
            a[(xx - 600) ** 2 + (yy - 500) ** 2 <= 30 ** 2] = 0.9          # a round hub of the design
            a[100:104, 100:900] = 0.9
            return a
        ref, live = layout(0), layout(1)
        live = np.maximum(live, _disc((768, 1024), 300, 300, 50.0, seed=5))  # the loose particle
        atlas = Atlas([Tile(ref, 0.0, 0.0, px, "t", "s1")])
        plain = [q for q in find_particles(live, px, d_range_m=(5e-6, 60e-6)) if q.kind == "particle"]
        self.assertEqual(len(plain), 2)                                     # hub and particle
        mask = exclude_from_atlas(atlas, (0.0, 0.0), px, scale=1.0)
        self.assertTrue(mask[500, 600])
        self.assertFalse(mask[300, 300])
        kept = [q for q in find_particles(live, px, d_range_m=(5e-6, 60e-6), exclude=mask) if q.kind == "particle"]
        self.assertEqual(len(kept), 1)
        self.assertLess(math.hypot(kept[0].u - 300, kept[0].v - 300), 1.5)
        self.assertIsNone(exclude_from_atlas(atlas, (2e-3, 0.0), px))        # no coverage

    @unittest.skipUnless(HAVE_MEMS and HAVE_MEMS7, "real frames of two seeds not on this machine")
    def test_real_frame_of_one_seed_masked_from_the_other(self):
        # Seed 731 frame at 150x; mask from the nine 300x tiles of seed 7 (averaged down) and from its
        # single 100x overview. The two spheres of seed 731 stay, the layout candidates go.
        import re
        from lab.recog.reference import exclude_from_atlas

        f = _meta(MEMS)["064_cap_m150_etd_focused.png"]
        c, px = f["controls"], float(f["readouts"]["pixel"])
        img = _png(MEMS / f["file"])
        plain = [q for q in find_particles(img, px) if q.kind == "particle"]
        for sel in (r"^0[23]\d_etd_m300_x", r"^027_ov100_etd"):
            atlas = Atlas.from_dir(MEMS7, select=lambda q: re.search(sel, q["file"]) is not None)
            mask = exclude_from_atlas(atlas, (c["stageX"], c["stageY"]), px)
            kept = [q for q in find_particles(img, px, exclude=mask) if q.kind == "particle"]
            self.assertLess(len(kept), 0.2 * len(plain))
            big = sorted(q.size_m * 1e6 for q in kept if q.size_m > 10e-6)
            self.assertEqual(len(big), 2)
            self.assertAlmostEqual(big[0], 23.5, delta=1.0)
            self.assertAlmostEqual(big[1], 25.3, delta=1.0)


def _grating(shape=(768, 1024), pitch=32.0, wire=17, axis=0, noise=0.06, seed=0):
    H, W = shape
    n = W if axis == 0 else H
    line = np.where((np.arange(n) % pitch) < wire, 0.55, 0.15).astype(np.float32)
    a = np.tile(line[None, :], (H, 1)) if axis == 0 else np.tile(line[:, None], (1, W))
    return a, np.random.default_rng(seed)


class GratingSynthetic(unittest.TestCase):
    def test_break_and_bridge_both_directions(self):
        from lab.recog.grating import describe_grating, grating_candidates

        px = 52.8e-9
        for axis in (0, 1):
            clean, rng = _grating(axis=axis, seed=axis)
            noisy = np.clip(clean + rng.normal(0, 0.06, clean.shape), 0, 1).astype(np.float32)
            g = describe_grating(noisy)
            self.assertEqual(g.axis, axis)
            self.assertAlmostEqual(g.pitch_px, 32.0, delta=0.5)
            for kind in ("break", "bridge"):
                self.assertEqual(grating_candidates(noisy, px, kind, k_sigma=8.0), [], (axis, kind))
            for kind, lo, hi, level in (("break", 320, 337, 0.15), ("bridge", 337, 352, 0.55)):
                a = clean.copy()
                if axis == 0:
                    a[400:406, lo:hi] = level
                else:
                    a[lo:hi, 400:406] = level
                a = np.clip(a + rng.normal(0, 0.06, a.shape), 0, 1).astype(np.float32)
                c = grating_candidates(a, px, kind, k_sigma=8.0)
                self.assertGreaterEqual(len(c), 1, (axis, kind))
                across, along = (c[0].u, c[0].v) if axis == 0 else (c[0].v, c[0].u)
                self.assertAlmostEqual(across, 0.5 * (lo + hi - 1), delta=4.0)
                self.assertAlmostEqual(along, 402.5, delta=4.0)
                self.assertGreater(c[0].info["spans"], 0.8)

    def test_no_grating(self):
        from lab.recog.grating import describe_grating, grating_candidates

        a = np.clip(0.3 + np.random.default_rng(3).normal(0, 0.05, (768, 1024)), 0, 1).astype(np.float32)
        self.assertIsNone(describe_grating(a))
        self.assertEqual(grating_candidates(a, 1e-7, "break"), [])


@unittest.skipUnless(HAVE_ASIC, "real asic frames not on this machine")
class GratingReal(unittest.TestCase):
    def test_bands_of_the_stepped_window(self):
        # Backscattered electron frames at the hunt start settings, 2350x: vertical wires of pitch 1.70 um
        # (frame 031) and horizontal wires of pitch 0.93 um (frame 032). No defect in either: nothing
        # reaches the threshold of 8 (the largest values seen are 5.2 to 6.2).
        from lab.recog.grating import describe_grating, grating_candidates

        meta = _meta(ASIC)
        for name, axis, pitch in (("031_hunt_fine4_bse_m2350.png", 0, 1.695e-6), ("032_hunt_fine3_bse_m2350.png", 1, 0.928e-6)):
            px = float(meta[name]["readouts"]["pixel"])
            img = _png(ASIC / name)
            g = describe_grating(img)
            self.assertEqual(g.axis, axis)
            self.assertAlmostEqual(g.pitch_px * px, pitch, delta=0.02e-6)
            for kind in ("break", "bridge"):
                self.assertEqual(grating_candidates(img, px, kind, k_sigma=8.0), [], (name, kind))
                top = grating_candidates(img, px, kind, k_sigma=3.0)
                self.assertLess(top[0].info["snr"], 7.0, (name, kind))

    def test_break_made_of_real_pixels(self):
        # 0.2 um of one wire replaced by the pixels of the gap beside it (4 rows of real pixels).
        from lab.recog.grating import describe_grating, grating_candidates
        from lab.recog.api import find_target

        name = "031_hunt_fine4_bse_m2350.png"
        px = float(_meta(ASIC)[name]["readouts"]["pixel"])
        img = _png(ASIC / name).copy()
        g = describe_grating(img)
        starts = np.flatnonzero(np.diff(g.is_wire.astype(int)) == 1) + 1
        s0 = int(starts[len(starts) // 2])
        s1 = s0 + int(np.argmin(g.is_wire[s0:]))
        w = s1 - s0
        gap0 = s1 + int(np.argmax(g.is_gap[s1:]))
        gw = int(np.argmin(g.is_gap[gap0:]))                               # pure gap columns only
        self.assertGreaterEqual(gw, 4)
        cols = gap0 + (np.arange(w + 6) % gw)
        img[300:304, s0 - 3:s1 + 3] = img[300:304][:, cols]
        c = find_target(img, px, "hunt-track-crack")
        self.assertGreaterEqual(len(c), 1)
        self.assertAlmostEqual(c[0].u, 0.5 * (s0 + s1 - 1), delta=4.0)
        self.assertAlmostEqual(c[0].v, 301.5, delta=4.0)
        self.assertGreater(c[0].info["snr"], 12.0)
        self.assertEqual(find_target(img, px, "hunt-track-short"), [])
        self.assertFalse(c[0].info["scratch"])

    def test_scratch_across_the_wires_is_not_a_break(self):
        # "A surface scratch does not count": a dark line 0.16 um wide that crosses nine wires at 25 degrees to
        # the across direction (pixels darkened to 30 %), and one break made of real pixels elsewhere.
        from lab.recog.grating import describe_grating, grating_candidates

        name = "031_hunt_fine4_bse_m2350.png"
        px = float(_meta(ASIC)[name]["readouts"]["pixel"])
        base = _png(ASIC / name)
        g = describe_grating(base)
        starts = np.flatnonzero(np.diff(g.is_wire.astype(int)) == 1) + 1
        vv, uu = np.mgrid[0:base.shape[0], 0:base.shape[1]]
        u0, u1 = float(starts[4]) - 8, float(starts[13]) - 8
        for angle in (0.0, 25.0, -50.0):
            img = base.copy()
            t = math.tan(math.radians(angle))
            line = (np.abs(vv - (520.0 + t * (uu - u0))) * math.cos(math.radians(angle)) <= 1.5) & (uu >= u0) & (uu <= u1)
            img[line] = 0.3 * img[line]
            only = grating_candidates(img, px, "break", k_sigma=8.0)
            self.assertGreaterEqual(len(only), 3, angle)
            self.assertEqual(len({round(c.u / g.pitch_px) for c in only}), len(only), angle)      # one per wire
            self.assertTrue(all(c.info["scratch"] for c in only), (angle, [(c.u, c.v, c.info["snr"]) for c in only if not c.info["scratch"]]))
            s0 = int(starts[len(starts) // 2 + 6])
            s1 = s0 + int(np.argmin(g.is_wire[s0:]))
            gap0 = s1 + int(np.argmax(g.is_gap[s1:]))
            gw = int(np.argmin(g.is_gap[gap0:]))
            cols = gap0 + (np.arange(s1 - s0 + 6) % gw)
            img[200:204, s0 - 3:s1 + 3] = img[200:204][:, cols]
            c = grating_candidates(img, px, "break", k_sigma=8.0)
            self.assertFalse(c[0].info["scratch"], angle)
            self.assertAlmostEqual(c[0].u, 0.5 * (s0 + s1 - 1), delta=4.0)
            self.assertAlmostEqual(c[0].v, 201.5, delta=4.0)
            self.assertTrue(all(k.info["scratch"] for k in c[1:]), angle)


def _comb(shape=(768, 1024), axis=1, noise=0.03, seed=0):
    """Comb like soimems at 825x: fingers 27 px, gaps 14 and 45 px, period 113 px; fingers end at two columns."""
    H, W = shape
    n, m = (H, W) if axis == 1 else (W, H)
    pos = np.arange(n) % 113
    fixed = pos < 27                                    # finger from the left anchor
    moving = (pos >= 41) & (pos < 68)                   # finger from the right
    a = np.full((n, m), 0.08, np.float32)
    a[fixed, : int(0.85 * m)] = 0.37
    a[moving, int(0.15 * m):] = 0.37
    a[:, : int(0.04 * m)] = 0.85                        # gold bar
    if axis == 0:
        a = a.T.copy()
    rng = np.random.default_rng(seed)
    return a, rng


class GratingGlitch(unittest.TestCase):
    def test_two_line_glitch_is_no_bridge(self):
        # request 03, asic, 2350x: bright glitches on two adjacent scan lines in the gaps between the wires
        # scored up to 18.4 as bridges. They are no candidate; a particle bridging two wires still is.
        from lab.recog.grating import grating_candidates

        px = 0.127 / 2350 / 1024
        rng = np.random.default_rng(4)
        pitch = 32.1                                        # 1.70 um band
        for vertical in (True, False):
            x = np.arange(1024 if vertical else 768)
            prof = np.where((x % pitch) < 0.55 * pitch, 0.70, 0.25).astype(np.float32)
            clean = np.tile(prof, (768, 1)) if vertical else np.tile(prof[:, None], (1, 1024))
            a = clean.copy()
            for (v, u) in ((200, 300), (420, 610), (650, 150)):
                g0 = int(pitch * round(u / pitch) + 0.6 * pitch)      # inside a gap
                if vertical:
                    a[v, g0 - 6:g0 + 22] += 0.5
                    a[v + 1, g0 - 3:g0 + 26] += 0.5
                else:
                    v2 = int(pitch * round(v / pitch) + 0.75 * pitch)
                    a[v2, u:u + 30] += 0.5
                    a[v2 + 1, u + 3:u + 34] += 0.5
            a = np.clip(a + rng.normal(0, 0.05, a.shape), 0, 1).astype(np.float32)
            self.assertEqual(grating_candidates(a, px, "bridge", k_sigma=8.0), [], vertical)
            b = clean.copy()
            vv, uu = np.mgrid[0:768, 0:1024]
            cu, cv = (pitch * 15 + 0.775 * pitch, 400.0) if vertical else (500.0, pitch * 12 + 0.775 * pitch)
            b += 0.45 * np.clip(13.0 - np.hypot(uu - cu, vv - cv), 0, 1).astype(np.float32)   # 1.4 um particle
            b = np.clip(b + rng.normal(0, 0.05, b.shape), 0, 1).astype(np.float32)
            c = grating_candidates(b, px, "bridge", k_sigma=8.0)
            self.assertGreaterEqual(len(c), 1, vertical)
            self.assertLess(math.hypot(c[0].u - cu, c[0].v - cv) * px, 0.6e-6, vertical)


class GapSynthetic(unittest.TestCase):
    def test_particle_in_a_gap_both_directions(self):
        from lab.recog.gap import finger_axis, gap_candidates

        px = 150e-9
        for axis in (1, 0):
            clean, rng = _comb(axis=axis, seed=axis)
            noisy = np.clip(clean + rng.normal(0, 0.03, clean.shape), 0, 1).astype(np.float32)
            self.assertEqual(finger_axis(noisy), axis)
            self.assertEqual(gap_candidates(noisy, px), [], axis)
            for across, along in ((34.0, 500.3), (90.5, 300.0), (113 * 3 + 30.0, 640.0)):   # narrow gap, wide gap, at a finger edge
                a = clean.copy()
                u, v = (along, across) if axis == 1 else (across, along)
                vv, uu = np.mgrid[0:a.shape[0], 0:a.shape[1]]
                a += 0.3 * np.exp(-((uu - u) ** 2 + (vv - v) ** 2) / (2 * 1.6 ** 2)).astype(np.float32)
                a = np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)
                c = gap_candidates(a, px)
                self.assertGreaterEqual(len(c), 1, (axis, across))
                self.assertLess(math.hypot(c[0].u - u, c[0].v - v), 1.0, (axis, across))
                self.assertFalse(c[0].info["too_big"])
                self.assertEqual(len(c), 1, (axis, across))

    def test_grain_at_the_verify_magnification(self):
        # 9300x (pixel 13.3 nm): finger 300 px, narrow gap 158 px; the window across the fingers (14 um)
        # is longer than the frame is high, so it leaves the frame on both sides. The fingers must stay
        # fingers there: dust on a finger is not a candidate.
        from lab.recog.gap import gap_candidates

        px = 0.127 / 9300 / 1024
        clean = np.full((768, 1024), 0.08, np.float32)
        clean[:100] = 0.37
        clean[258:558] = 0.37
        rng = np.random.default_rng(11)
        noisy = np.clip(clean + rng.normal(0, 0.03, clean.shape), 0, 1).astype(np.float32)
        self.assertEqual(gap_candidates(noisy, px), [])
        vv, uu = np.mgrid[0:768, 0:1024]
        for d_um, u, v in ((0.6, 500.0, 180.0), (0.3, 300.0, 660.0), (0.9, 700.0, 150.0)):
            r = 0.5 * d_um * 1e-6 / px
            a = clean + 0.3 * np.clip(r + 0.5 - np.hypot(uu - u, vv - v), 0, 1).astype(np.float32)
            a = np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)
            c = gap_candidates(a, px)
            self.assertGreaterEqual(len(c), 1, d_um)
            self.assertLess(math.hypot(c[0].u - u, c[0].v - v) * px, 0.1e-6, d_um)
            self.assertFalse(c[0].info["too_big"], d_um)
        from lab.recog.gap import gap_mask, line_median_residual

        _, base, axis = line_median_residual(noisy, px)
        self.assertAlmostEqual(float(gap_mask(base, px, axis).mean()), (158 + 210) / 768.0, delta=0.03)
        a = clean + 0.3 * np.clip(23.0 - np.hypot(uu - 500.0, vv - 400.0), 0, 1).astype(np.float32)   # 0.6 um, on a finger
        a = np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)
        self.assertEqual(gap_candidates(a, px), [])

    def test_dust_outside_the_gaps_and_streaks_are_ignored(self):
        from lab.recog.gap import gap_candidates

        px = 150e-9
        clean, rng = _comb(seed=5)
        a = clean.copy()
        vv, uu = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        a += 0.4 * np.exp(-((uu - 400.0) ** 2 + (vv - 13.0 - 113 * 2) ** 2) / (2 * 1.6 ** 2)).astype(np.float32)   # on a finger
        a[113 * 4 + 28, 300:330] += 0.6                    # streak in a gap, one scan line beside a finger edge
        a[113 * 5 + 90, 600:640] += 0.6                    # streak in the middle of a wide gap
        a[113 * 2 + 80:113 * 2 + 100, 200:220] += 0.3      # 3 um object in a gap: too big
        a = np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)
        c = gap_candidates(a, px)
        self.assertTrue(all(k.info["too_big"] for k in c), [(k.u, k.v, k.info) for k in c])


    def test_two_line_glitches_in_a_gap(self):
        # request 03 (soimems, 1650x): a glitch on two adjacent scan lines, shifted by a few pixels, inside a
        # gap reached SNR 11 and 15. It is not a grain; a grain of 0.3 um beside it is still found.
        from lab.recog.gap import gap_candidates

        px = 0.127 / 1650 / 1024
        clean, rng = _comb(seed=7)
        vv, uu = np.mgrid[0:clean.shape[0], 0:clean.shape[1]]
        for row in (113 * 4 + 30, 113 * 5 + 90, 113 * 2 + 75):
            a = clean.copy()
            a[row, 500:530] += 0.5
            a[row + 1, 505:540] += 0.5
            a = np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)
            self.assertEqual([c for c in gap_candidates(a, px) if not c.info["too_big"]], [], row)
        r = 0.5 * 0.3e-6 / px
        a = clean.copy()
        a[113 * 4 + 30, 500:530] += 0.5
        a[113 * 4 + 31, 505:540] += 0.5
        a += 0.3 * np.clip(r + 0.5 - np.hypot(uu - 700.0, vv - (113 * 5 + 90.0)), 0, 1).astype(np.float32)
        a = np.clip(a + rng.normal(0, 0.03, a.shape), 0, 1).astype(np.float32)
        c = gap_candidates(a, px)
        self.assertEqual(len(c), 1)
        self.assertLess(math.hypot(c[0].u - 700.0, c[0].v - (113 * 5 + 90.0)), 1.5)


    def test_pad_corner_without_a_comb(self):
        # gap-particle rehearsal, sandbox seed 7, 1650x: a tile with a gold bar in a grey frame on the dark
        # floor and no comb; a bright dot on the floor at the inner corner scored 14.6. Outside a comb no
        # peak is a candidate; inside the comb of the same frame size the grain is found.
        from lab.recog.gap import gap_candidates

        px = 0.127 / 1650 / 1024
        rng = np.random.default_rng(21)
        a = np.full((768, 1024), 0.10, np.float32)
        a[0:520, 250:420] = 0.45                            # grey frame of the bar
        a[0:480, 280:390] = 0.85                            # gold bar
        a[150:250, 420:1024] = 0.45                         # a beam to the right, 7.5 um wide
        vv, uu = np.mgrid[0:768, 0:1024]
        for (u, v) in ((440.0, 300.0), (600.0, 400.0), (300.0, 600.0)):
            b = a + 0.4 * np.exp(-((uu - u) ** 2 + (vv - v) ** 2) / (2 * 2.5 ** 2)).astype(np.float32)
            b = np.clip(b + rng.normal(0, 0.03, b.shape), 0, 1).astype(np.float32)
            self.assertEqual(gap_candidates(b, px, k_sigma=5.0), [], (u, v))
        clean, _ = _comb(seed=3)                            # drawn at 825x (pixel 150 nm)
        b = clean + 0.3 * np.exp(-((uu - 600.0) ** 2 + (vv - (113 * 3 + 34.0)) ** 2) / (2 * 1.6 ** 2)).astype(np.float32)
        b = np.clip(b + rng.normal(0, 0.03, b.shape), 0, 1).astype(np.float32)
        c = gap_candidates(b, 150e-9)
        self.assertEqual(len(c), 1)
        self.assertGreaterEqual(c[0].info["n_gaps"], 3)


@unittest.skipUnless(HAVE_SOI, "real soimems frames not on this machine")
class GapReal(unittest.TestCase):
    def test_comb_frames_without_a_particle(self):
        # Backscattered electron frames of the comb at the settings of the particle hunts, 825x and 2500x,
        # and at 5 kV with automatic contrast, 825x and 1650x: nothing reaches 8 (largest values 6.1 to 7.5).
        from lab.recog.gap import gap_candidates

        meta = _meta(SOI)
        for name in ("033_hunt_comb0_bse_m825.png", "034_hunt_fingers_bse_m2500.png", "054_comb0_bse_m825.png", "055_comb0_bse_m1650.png"):
            px = float(meta[name]["readouts"]["pixel"])
            self.assertEqual(gap_candidates(_png(SOI / name), px), [], name)

    def test_particle_added_to_a_real_frame(self):
        # 0.6 um bright grain in a narrow gap and in a wide gap of the 1650x frame (pixel 75 nm)
        from lab.recog.api import find_target
        from lab.recog.gap import gap_mask, line_median_residual

        name = "055_comb0_bse_m1650.png"
        px = float(_meta(SOI)[name]["readouts"]["pixel"])
        base_img = _png(SOI / name).astype(np.float32) / 65535.0
        res, base, axis = line_median_residual(base_img, px)
        self.assertEqual(axis, 1)
        gap = gap_mask(base, px, axis)
        self.assertGreater(gap.mean(), 0.3)
        from lab.recog.gap import _run_length

        run = _run_length(gap, 0) * px
        finger = float(np.median(base[~gap]))
        floor = float(np.median(base[gap]))
        vv, uu = np.mgrid[0:768, 0:1024]
        for lo, hi in ((1.5e-6, 3.0e-6), (5.0e-6, 8.0e-6)):
            sel = np.argwhere(gap & (run > lo) & (run < hi) & (uu > 200) & (uu < 800) & (vv > 100) & (vv < 660))
            v0, u0 = sel[len(sel) // 2]
            while gap[v0 + 1, u0]:                           # sel is in row order: go to the last row of this gap,
                v0 += 1
            edge_v = v0                                      # then to its middle
            v0 -= int(run[v0, u0] / px / 2)
            img = base_img + (finger - floor) * np.exp(-((uu - u0) ** 2 + (vv - v0) ** 2) / (2 * 3.4 ** 2)).astype(np.float32)
            c = find_target(np.clip(img, 0, 1), px, "hunt-gap-particle")
            self.assertGreaterEqual(len(c), 1)
            self.assertLess(math.hypot(c[0].u - u0, c[0].v - v0) * px, 0.15e-6)
            # the same grain centred on the edge of the finger: half of it is in the gap; weaker, still located
            img = base_img + (finger - floor) * np.exp(-((uu - u0) ** 2 + (vv - edge_v) ** 2) / (2 * 3.4 ** 2)).astype(np.float32)
            e = find_target(np.clip(img, 0, 1), px, "hunt-gap-particle", k_sigma=6.0)
            self.assertGreaterEqual(len(e), 1)
            self.assertLess(math.hypot(e[0].u - u0, e[0].v - edge_v) * px, 0.15e-6)
            self.assertFalse(c[0].info["too_big"])
            self.assertAlmostEqual(c[0].info["gap_m"], 2.1e-6 if hi < 4e-6 else 6.8e-6, delta=0.5e-6)


def _pad(shape=(768, 1024), noise=0.094, seed=0):
    a = np.full(shape, 0.27, np.float32)
    a[150:600, 250:750] = 0.83
    return a, np.random.default_rng(seed)


def _add_line(a, u0, v0, theta, length, width, level):
    vv, uu = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    t = (uu - u0) * math.cos(theta) + (vv - v0) * math.sin(theta)
    q = -(uu - u0) * math.sin(theta) + (vv - v0) * math.cos(theta)
    cov = np.clip(width / 2 + 0.5 - np.abs(q), 0, 1) * np.clip(length / 2 + 0.5 - np.abs(t), 0, 1)
    return a * (1 - cov) + level * cov


class PadSynthetic(unittest.TestCase):
    def test_crack_is_found_and_dust_is_not(self):
        from lab.recog.pad import find_pad_crack

        px = 248e-9                                         # 500x
        clean, rng = _pad()
        noisy = np.clip(clean + rng.normal(0, 0.094, clean.shape), 0, 1).astype(np.float32)
        self.assertEqual(find_pad_crack(noisy, px), [])
        for theta in (0.3, 1.2, 2.5):
            a = _add_line(clean, 520.0, 380.0, theta, 40.0, 1.2, 0.27)     # 10 um long, 0.3 um wide
            vv, uu = np.mgrid[0:768, 0:1024]
            a = a - 0.5 * np.exp(-((uu - 350.0) ** 2 + (vv - 250.0) ** 2) / (2 * 2.5 ** 2))   # a dark grain, 1.5 um
            a[450, 300:340] = 0.3                                            # a dark line-noise streak
            a = np.clip(a + rng.normal(0, 0.094, a.shape), 0, 1).astype(np.float32)
            c = find_pad_crack(a, px)
            self.assertGreaterEqual(len(c), 1, theta)
            self.assertTrue(c[0].info["is_line"])
            self.assertLess(math.hypot(c[0].u - 520.0, c[0].v - 380.0) * px, 0.6e-6, theta)
            self.assertAlmostEqual(c[0].info["length_m"], 10e-6, delta=2.5e-6)
            self.assertFalse(c[0].info["cut"])
            lines = [k for k in c if k.info["is_line"]]
            self.assertEqual(len(lines), 1, [(k.u, k.v, k.info) for k in lines])


    def test_two_line_dash_is_not_a_crack(self):
        # pad-crack rehearsal, sandbox seed 7, 1000x: the fallback took a dark dash on two adjacent scan
        # lines (SNR 5.7). Such dashes are no candidate even at a low threshold; a crack along the scan lines
        # (0.5 um wide, 15 um long) still is.
        from lab.recog.pad import find_pad_crack

        px = 0.127 / 1000 / 1024
        clean, rng = _pad()
        a = clean.copy()
        for (v, u0, n) in ((300, 420, 40), (500, 600, 25), (420, 380, 60)):
            a[v, u0:u0 + n] -= 0.45
            a[v + 1, u0 + 4:u0 + n + 6] -= 0.45
        a = np.clip(a + rng.normal(0, 0.094, a.shape), 0, 1).astype(np.float32)
        self.assertEqual(find_pad_crack(a, px, k_sigma=5.0), [])
        b = _add_line(clean, 520.0, 380.0, 0.0, 121.0, 4.0, 0.27)        # along the scan lines
        b = np.clip(b + rng.normal(0, 0.094, b.shape), 0, 1).astype(np.float32)
        c = find_pad_crack(b, px)
        self.assertGreaterEqual(len(c), 1)
        self.assertLess(math.hypot(c[0].u - 520.0, c[0].v - 380.0) * px, 1.0e-6)

    def test_frame_inside_a_pad_at_the_verify_magnification(self):
        # 3300x: the field (38 x 29 um) lies inside a 61 um pad, so the frame has one level only; with a
        # pad edge in view, a crack 0.3 um wide (8 pixels) that runs to the edge must stay in the mask
        from lab.recog.pad import find_pad_crack, pad_mask

        px = 0.127 / 3300 / 1024
        rng = np.random.default_rng(3)
        for edge in (False, True):
            clean = np.full((768, 1024), 0.83, np.float32)
            if edge:
                clean[:, 820:] = 0.27
            noisy = np.clip(clean + rng.normal(0, 0.094, clean.shape), 0, 1).astype(np.float32)
            self.assertGreater(pad_mask(noisy, px).mean(), 0.55, edge)
            self.assertEqual(find_pad_crack(noisy, px), [], edge)
            if not edge:
                self.assertFalse(pad_mask(noisy * 0.33, px).any())        # one level, not gold: no pad
            for theta, length_um in ((0.4, 10.0), (2.0, 20.0)):
                a = _add_line(clean, 430.0, 380.0, theta, length_um * 1e-6 / px, 0.3e-6 / px, 0.27)
                a = np.clip(a + rng.normal(0, 0.094, a.shape), 0, 1).astype(np.float32)
                c = find_pad_crack(a, px)
                self.assertGreaterEqual(len(c), 1, (edge, theta))
                self.assertTrue(c[0].info["is_line"])
                self.assertLess(math.hypot(c[0].u - 430.0, c[0].v - 380.0) * px, 0.6e-6, (edge, theta))
            a = _add_line(clean, 800.0, 380.0, 0.2, 20e-6 / px, 0.3e-6 / px, 0.27)   # runs out of the pad or the frame
            a = np.clip(a + rng.normal(0, 0.094, a.shape), 0, 1).astype(np.float32)
            c = find_pad_crack(a, px)
            self.assertGreaterEqual(len(c), 1, edge)
            self.assertTrue(c[0].info["cut"], edge)


@unittest.skipUnless(HAVE_SOI, "real soimems frames not on this machine")
class PadReal(unittest.TestCase):
    def test_gold_pads_without_a_crack(self):
        # 300x and 500x backscattered electron frames with three and two gold pads: largest value 5.3, threshold 7
        from lab.recog.api import find_target
        from lab.recog.pad import pad_mask

        meta = _meta(SOI)
        for name, n_pads in (("024_hunt_bse_m300_x+400_y-150.png", 3), ("031_hunt_pads0_bse_m500.png", 2), ("032_hunt_pads1_bse_m500.png", 2)):
            px = float(meta[name]["readouts"]["pixel"])
            img = _png(SOI / name)
            m = pad_mask(img.astype(np.float32) / 65535.0, px)
            _, n = ndi.label(m)
            self.assertGreaterEqual(n, n_pads, name)
            self.assertEqual(find_target(img, px, "hunt-pad-crack"), [], name)

    def test_crack_added_to_a_real_pad(self):
        from lab.recog.pad import find_pad_crack, pad_mask

        name = "031_hunt_pads0_bse_m500.png"
        px = float(_meta(SOI)[name]["readouts"]["pixel"])
        a = _png(SOI / name).astype(np.float32) / 65535.0
        m = ndi.binary_erosion(pad_mask(a, px), iterations=40)
        v0, u0 = np.argwhere(m)[m.sum() // 2]
        img = _add_line(a, float(u0), float(v0), 0.9, 6e-6 / px, 0.3e-6 / px, float(np.percentile(a, 30)))
        c = find_pad_crack(img.astype(np.float32), px)
        self.assertGreaterEqual(len(c), 1)
        self.assertTrue(c[0].info["is_line"])
        self.assertLess(math.hypot(c[0].u - u0, c[0].v - v0) * px, 0.6e-6)


def _lens_frame(rng, patch=None, noise=0.03):
    """Metalens chip at 100x as in the real overviews: chip 0.70, lens disc 0.76 of 280 pixels with faint
    zones at its centre, square test area beside the lens, bright scan lines. ``patch`` = (u, v, side, level)."""
    vv, uu = np.mgrid[0:768, 0:1024].astype(np.float32)
    a = np.full((768, 1024), 0.30, np.float32)
    a[20:750, 100:900] = 0.70
    r = np.hypot(uu - 520.0, vv - 370.0)
    a = np.where(r < 140.0, 0.76 + 0.03 * np.cos(r / 5.0) * (r < 40.0), a).astype(np.float32)
    a[321:369, 696:744] = 0.79                                  # test area, 60 um
    if patch is not None:
        u, v, side, level = patch
        a += level * np.clip(side / 2 + 0.5 - np.abs(uu - u), 0, 1) * np.clip(side / 2 + 0.5 - np.abs(vv - v), 0, 1)
    for row in rng.integers(0, 768, 30):
        a[row:row + int(rng.integers(1, 3)), 100:900] += 0.05
    return np.clip(a + rng.normal(0, noise, a.shape), 0, 1).astype(np.float32)


class LensPatch(unittest.TestCase):
    PX = 0.127 / 100 / 1024

    def test_square_in_the_lens(self):
        from lab.recog.api import find_target
        from lab.recog.lens import find_lens

        rng = np.random.default_rng(31)
        clean = _lens_frame(rng)
        u, v, rad = find_lens(clean, self.PX)
        self.assertLess(math.hypot(u - 520.0, v - 370.0), 1.5)
        self.assertAlmostEqual(rad, 140.0, delta=3.0)
        self.assertEqual(find_target(clean, self.PX, "hunt-patch-etched"), [])
        from lab.recog.lens import find_test_area

        t = find_test_area(clean, self.PX)
        self.assertLess(math.hypot(t.u - 719.5, t.v - 344.5), 1.5)
        self.assertAlmostEqual(t.size_m, 48 * self.PX, delta=4 * self.PX)
        for pu, pv, side, level in ((575.3, 330.6, 8.0, -0.12), (450.0, 420.0, 18.0, 0.08), (520.0, 300.0, 12.0, -0.2)):
            c = find_target(_lens_frame(rng, (pu, pv, side, level)), self.PX, "hunt-patch-etched")
            self.assertGreaterEqual(len(c), 1, side)
            self.assertTrue(c[0].info["square"], side)
            self.assertLess(math.hypot(c[0].u - pu, c[0].v - pv) * self.PX, 1.5e-6, side)
            self.assertEqual(c[0].info["sign"], 1 if level > 0 else -1)
            self.assertAlmostEqual(c[0].size_m, side * self.PX, delta=0.35 * side * self.PX)

    @unittest.skipUnless((METALENS_FRAME.parent / "unetched_ov2.png").exists(), "real metalens frames not on this machine")
    def test_real_overviews(self):
        # two overviews at 100x of a team member (practice runs): one with the flat film square of 22.77 um
        # inside the lens, one of a lens without a patch
        from lab.recog.lens import find_lens, lens_patch_candidates

        img = _png(METALENS_FRAME.parent / "unetched_ov2.png")
        c = lens_patch_candidates(img, self.PX)
        self.assertGreaterEqual(len(c), 1)
        self.assertTrue(c[0].info["square"])
        self.assertLess(math.hypot(c[0].u - 489.5, c[0].v - 319.5), 1.5)
        self.assertAlmostEqual(c[0].size_m, 22.77e-6, delta=2.5e-6)
        self.assertEqual(sum(k.info["square"] for k in c), 1)
        self.assertAlmostEqual(2 * c[0].info["lens"][2] * self.PX, 343e-6, delta=14e-6)
        clean = _png(METALENS_FRAME.parent / "ov_metalens.png")
        self.assertEqual(lens_patch_candidates(clean, self.PX), [])
        from lab.recog.lens import find_test_area

        for frame, u, v in ((img, 670.6, 211.6), (clean, 722.6, 344.5)):      # the square test area beside the lens
            t = find_test_area(frame, self.PX)
            self.assertIsNotNone(t)
            self.assertLess(math.hypot(t.u - u, t.v - v), 1.5)
            self.assertAlmostEqual(t.size_m, 58e-6, delta=4e-6)
        self.assertAlmostEqual(2 * find_lens(clean, self.PX)[2] * self.PX, 343e-6, delta=14e-6)
        self.assertAlmostEqual(2 * find_lens(img, self.PX)[2] * self.PX, 343e-6, delta=14e-6)   # raw frame with bright scan lines


class Specimen(unittest.TestCase):
    PX = 0.127 / 100 / 1024

    def test_no_layout(self):
        from lab.recog.specimen import identify_specimen

        rng = np.random.default_rng(41)
        name, conf, info = identify_specimen(np.clip(0.4 + rng.normal(0, 0.05, (768, 1024)), 0, 1).astype(np.float32), self.PX)
        self.assertEqual(name, "unknown")
        self.assertLess(conf, 0.3)
        name, conf, _ = identify_specimen(_lens_frame(rng), self.PX)        # a lens disc and no stored layout
        self.assertEqual(name, "metalens")

    @unittest.skipUnless(HAVE_ASIC and HAVE_SOI and HAVE_MEMS7, "real overviews not on this machine")
    def test_our_overviews_at_other_settings(self):
        # the stored maps come from the hunt_ov100 frames; these are other frames of the same specimens
        from lab.recog.specimen import identify_specimen

        for d, want, files in ((ASIC, "asic", ("034_hv_ov100_etd_hv5000.png", "035_hv_ov100_etd_hv10000.png")),
                               (SOI, "soimems", ("051_ov100_bse.png", "058_ov100_etd_hv15000.png")),
                               (MEMS7, "mems", ("037_ov100_bse.png", "038_m150_bse.png"))):
            meta = _meta(d)
            for f in files:
                name, conf, info = identify_specimen(_png(d / f), float(meta[f]["readouts"]["pixel"]))
                self.assertEqual(name, want, (f, info["scores"]))
                self.assertGreater(conf, 0.8, f)
        # turned by 3 degrees and displaced by 80 um
        f = "018_hunt_ov100_bse.png"
        a = ndi.shift(ndi.rotate(_png(SOI / f).astype(np.float32), 3.0, reshape=False, mode="nearest"), (40, -65), mode="nearest")
        self.assertEqual(identify_specimen(a / 65535.0, self.PX)[0], "soimems")

    @unittest.skipUnless(HAVE_MEMS, "real mems frames of seed 731 not on this machine")
    def test_another_seed(self):
        from lab.recog.specimen import identify_specimen

        f = "066_cap_m150_bse_focused.png"                                   # seed 731; the stored map is seed 7
        name, conf, _ = identify_specimen(_png(MEMS / f), float(_meta(MEMS)[f]["readouts"]["pixel"]))
        self.assertEqual(name, "mems")
        self.assertGreater(conf, 0.8)

    @unittest.skipUnless((METALENS_FRAME.parent / "try-hunt-particle-find_ov100.png").exists(), "practice overviews not on this machine")
    def test_practice_overviews(self):
        # overviews of a team member from practice runs: another run of asic, and two of metalens
        from lab.recog.specimen import identify_specimen

        d = METALENS_FRAME.parent
        name, conf, info = identify_specimen(_png(d / "try-hunt-particle-find_ov100.png"), self.PX)
        self.assertEqual(name, "asic", info["scores"])
        self.assertGreater(conf, 0.8)
        for f in ("unetched_ov2.png", "ov_metalens.png"):
            self.assertEqual(identify_specimen(_png(d / f), self.PX)[0], "metalens", f)


class Cone(unittest.TestCase):
    H = 0.6e-6

    def test_tilted_outline(self):
        px, tilt = 0.127 / 60000 / 1024, 0.7854
        for th_deg in (5.0, 12.0):
            th = math.radians(th_deg)
            img = render_pillar((320, 320), px, 250e-9, th, self.H, tilt, 6e-9, 0.03, rng=np.random.default_rng(2),
                                centre=(160.0, 160.0 + 0.5 * self.H * math.sin(tilt) / px))
            rows, hw, _ = row_halfwidths(img, 160, 160, 158)
            m = halfwidth_fit(rows, hw, px, tilt, self.H)
            self.assertTrue(math.isfinite(m.value))
            self.assertLess(abs(m.value / th - 1.0), 0.05, th_deg)

    def test_top_down_ring(self):
        px = 0.127 / 60000 / 1024
        th = math.radians(8.0)
        img = render_pillar((320, 320), px, 250e-9, th, self.H, 0.0, 6e-9, 0.03, rng=np.random.default_rng(4),
                            centre=(160.0, 160.0))
        r, p = radial_profile(img, 160.0, 160.0, 1.5 * 250e-9 / px + 6)
        m = ring_width(r, p, px, self.H)
        self.assertTrue(m.ok, m.reason)
        self.assertLess(abs(m.value / th - 1.0), 0.05)


def _ramp_lattice(pitch_px, radius_px, ramp_px, angle=0.0, shape=(768, 1024), noise=0.01, seed=0):
    """Pillar lattice, rotated by ``angle``: top 0.6, a linear fall of width ``ramp_px`` centred on the radius to a dark
    band 0.3, dark for 6 px more, background 0.45."""
    H, W = shape
    yy, xx = np.mgrid[:H, :W].astype(float)
    c, s_ = math.cos(angle), math.sin(angle)
    q1 = (c * xx + s_ * yy) / pitch_px
    q2 = (-s_ * xx + c * yy) / pitch_px
    d = np.hypot(q1 - np.round(q1), q2 - np.round(q2)) * pitch_px
    t = np.clip((d - (radius_px - 0.5 * ramp_px)) / ramp_px, 0.0, 1.0)
    img = 0.6 - 0.3 * t
    img[d > radius_px + 0.5 * ramp_px + 6.0] = 0.45
    img = ndi.gaussian_filter(img, 0.7) + np.random.default_rng(seed).normal(0, noise, img.shape)
    return img.astype(np.float32)


class ConeLattice(unittest.TestCase):
    def test_period_centres_and_fall_width(self):
        px = 4e-9
        for angle in (0.0, 0.5):
            for pitch, radius, ramp in ((75.0, 20.0, 10.0), (140.0, 40.0, 20.0)):
                with self.subTest(angle=angle, pitch=pitch):
                    img = _ramp_lattice(pitch, radius, ramp, angle)
                    self.assertAlmostEqual(lattice_period(img, px) / px, pitch, delta=0.03 * pitch)
                    x, f, n, period = pillar_profile(img, px)
                    self.assertGreaterEqual(n, 8)
                    fw = fall_widths(x, f)
                    self.assertAlmostEqual(fw["x50_m"] / px, radius, delta=1.0)
                    self.assertAlmostEqual(fw["w1090_m"] / px, 0.8 * ramp, delta=1.5)

    def test_wider_fall_gives_larger_angle(self):
        px = 4e-9
        a = cone_angle(_ramp_lattice(120.0, 35.0, 8.0), px)
        b = cone_angle(_ramp_lattice(120.0, 35.0, 16.0), px)
        self.assertTrue(a.ok and b.ok, (a.reason, b.reason))
        self.assertGreater(b.value, a.value)
        self.assertGreater(b.info["w1090_m"], a.info["w1090_m"])

    def test_no_lattice_and_other_detector(self):
        flat = (0.4 + np.random.default_rng(1).normal(0, 0.01, (768, 1024))).astype(np.float32)
        self.assertFalse(cone_angle(flat, 4e-9).ok)
        m = cone_angle(_ramp_lattice(120.0, 35.0, 12.0), 4e-9, "etd")
        self.assertFalse(m.ok)
        self.assertEqual(m.reason, "detector_not_calibrated")

    def test_wide_pillars_with_a_bright_rim_are_centred(self):
        # pitch 170 px, radius 55 px, rim brighter than the top: the first maximum lies on the rim
        px, pitch, radius = 4.13e-9, 170.0, 55.0
        H, W = 768, 1024
        yy, xx = np.mgrid[:H, :W].astype(float)
        q1, q2 = (xx + 13.0) / pitch, (yy + 41.0) / pitch
        d = np.hypot(q1 - np.round(q1), q2 - np.round(q2)) * pitch
        t = np.clip((d - (radius - 4.0)) / 8.0, 0.0, 1.0)
        img = 0.30 + 0.06 * np.exp(-((d - (radius - 9.0)) / 5.0) ** 2) - 0.08 * t
        img[d > radius + 10.0] = 0.29
        img[(d > radius + 4.0) & (d <= radius + 10.0)] = 0.22
        img = ndi.gaussian_filter(img, 0.7) + np.random.default_rng(3).normal(0, 0.03, img.shape)
        x, f, n, period = pillar_profile(img.astype(np.float32), px)
        self.assertGreaterEqual(n, 6)
        fw = fall_widths(x, f)
        self.assertAlmostEqual(fw["x50_m"] / px, radius, delta=2.0)
        self.assertLess(fw["w1090_m"] / px, 10.0)

    def test_lattice_contrast_is_a_focus_score(self):
        px = 10e-9
        rng = np.random.default_rng(2)
        sharp = _ramp_lattice(35.0, 10.0, 4.0, 0.3, noise=0.08)
        c0, period = lattice_contrast(sharp, px)
        self.assertGreater(c0, 0.4)
        self.assertAlmostEqual(period / px, 35.0, delta=2.0)
        scores = [lattice_contrast(ndi.gaussian_filter(sharp, b) + rng.normal(0, 0.08, sharp.shape), px)[0]
                  for b in (6.0, 12.0, 18.0)]
        self.assertGreater(c0, scores[0])
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertLess(scores[2], 0.15)
        # horizontal scan bands and noise carry no lattice: the floor is the largest noise peak, about 0.15-0.2
        bands = np.repeat(rng.normal(0, 0.05, (sharp.shape[0], 1)), sharp.shape[1], axis=1)
        flat = 0.4 + bands + rng.normal(0, 0.03, sharp.shape)
        self.assertLess(lattice_contrast(flat.astype(np.float32), px)[0], 0.25)


class Api(unittest.TestCase):
    def test_measure_dispatch(self):
        from lab.recog.api import TASKS, find_target, measure

        self.assertEqual(len(TASKS), 9)
        m = measure(_disc((768, 1024), 512, 384, 80.0), 1e-7, "hunt-particle-size", detector="etd")
        self.assertTrue(m.ok, m.reason)
        self.assertLess(abs(m.value * EDGE_TO_TRUE["etd"] / 8e-6 - 1.0), 0.01)
        m = measure(_disc((768, 1024), 512, 384, 80.0), 1e-7, "hunt-particle-find")
        self.assertLess(abs(m.value / 8e-6 - 1.0), 0.02)
        px = 0.127 / 60000 / 1024
        th = math.radians(10.0)
        img = render_pillar((320, 320), px, 250e-9, th, 0.6e-6, 0.7854, 6e-9, 0.03, rng=np.random.default_rng(2),
                            centre=(160.0, 160.0 + 0.5 * 0.6e-6 * math.sin(0.7854) / px))
        self.assertLess(abs(measure(img, px, "hunt-cone-angle", tilt=0.7854).value / th - 1.0), 0.06)
        img = render_pillar((320, 320), px, 250e-9, th, 0.6e-6, 0.0, 6e-9, 0.03, rng=np.random.default_rng(3), centre=(160.0, 160.0))
        self.assertLess(abs(measure(img, px, "hunt-cone-angle").value / th - 1.0), 0.06)
        self.assertEqual(find_target(img, px, "hunt-track-crack"), [])          # no grating in the frame: nothing, not a guess
        self.assertEqual(find_target(img, px, "hunt-patch-etched"), [])         # no lens in this frame

    @unittest.skipUnless(HAVE_MEMS, "real mems frames not on this machine")
    def test_find_particle_real(self):
        from lab.recog.api import find_target

        f = _meta(MEMS)["066_cap_m150_bse_focused.png"]
        c = find_target(_png(MEMS / f["file"]), float(f["readouts"]["pixel"]), "hunt-particle-find")
        self.assertGreaterEqual(len(c), 2)
        self.assertAlmostEqual(c[0].size_m * 1e6, 23.2, delta=1.0)                 # the larger one first


if __name__ == "__main__":
    unittest.main()
