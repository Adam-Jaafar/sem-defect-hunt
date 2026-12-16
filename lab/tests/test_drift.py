"""Tests of lab/recog/drift.py on synthetic frames rendered with a known drift."""

import math
import unittest

import numpy as np
from scipy import ndimage as ndi

from lab.recog.core import CENTRE_U, CENTRE_V
from lab.recog.drift import DriftTracker, correct, estimate_direction, estimate_direction_info, parse_drift, register

H, W = 768, 1024


def readouts(pixel_m, sx, sy, drift_m, text=True, focus=0.00992):
    meta = "Z limit ≥ 3.00 mm (touch alarm) · eucentric"
    if drift_m > 0:
        v = drift_m * 1e6
        meta += f" · charge drift {v:.3g} µm" if v >= 1 else f" · charge drift {v * 1e3:.3g} nm"
    ro = {"pixel": pixel_m, "focus": focus, "stage": {"x": sx, "y": sy, "wd": 0.01, "tilt": 0, "rot": 0}}
    if text:
        ro["panel"] = {"instMeta": "", "stageMeta": meta}
    return ro


class Specimen:
    """Smooth random texture with scattered bright grains, on a grid of spacing q [m] centred on stage (0, 0)."""

    def __init__(self, q=40e-9, n=3000, seed=1, kind="texture", pitch=1.7e-6):
        self.q, self.n = q, n
        if kind == "texture":
            rng = np.random.default_rng(seed)
            f = ndi.gaussian_filter(rng.normal(size=(n, n)), 6.0)
            f = (f - f.mean()) / f.std()
            g = np.zeros((n, n))
            idx = rng.integers(0, n, size=(2, n * n // 4000))
            g[idx[0], idx[1]] = 1.0
            g = ndi.gaussian_filter(g, 3.0) * 30.0
            self.f = 0.5 + 0.08 * f + 0.4 * np.clip(g, 0, 1)
        else:   # stripes across X: lines along the image columns, periodic, nothing else
            x = (np.arange(n) - n / 2) * q
            row = 0.5 + 0.3 * np.sign(np.sin(2 * math.pi * x / pitch))
            self.f = np.tile(row, (n, 1))

    def frame(self, pixel_m, sx, sy, drift_m, direction, noise=0.02, seed=0):
        """Frame at stage (sx, sy): pixel (u, v) shows the true point S - (u - cu, v - cv) p - d n."""
        u = np.arange(W)
        v = np.arange(H)
        tx = sx - (u - CENTRE_U) * pixel_m - drift_m * direction[0]
        ty = sy - (v - CENTRE_V) * pixel_m - drift_m * direction[1]
        # specimen grid: index k <-> stage coordinate (k - n/2) q
        ku = tx / self.q + self.n / 2
        kv = ty / self.q + self.n / 2
        vv, uu = np.meshgrid(kv, ku, indexing="ij")
        img = ndi.map_coordinates(self.f, [vv, uu], order=1, mode="nearest")
        rng = np.random.default_rng(seed)
        return np.clip(img + noise * rng.normal(size=img.shape), 0, 1)


def angle_deg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b))))))


class ParseDrift(unittest.TestCase):
    def test_units_and_missing_text(self):
        base = "Z limit ≥ 3.00 mm (touch alarm) · eucentric"
        cases = {
            base + " · charge drift 13.8 µm": 13.8e-6,
            base + " · charge drift 29.9 nm": 29.9e-9,
            base + " · charge drift 2.82 μm": 2.82e-6,     # Greek mu instead of the micro sign
            base + " · charge drift 1.25 mm": 1.25e-3,
            base + " · Charge drift: 0.5 um": 0.5e-6,
            base + " · charge drift 3,5 µm": 3.5e-6,
            base: 0.0,
        }
        for text, want in cases.items():
            got = parse_drift({"panel": {"stageMeta": text}})
            self.assertIsNotNone(got, text)
            self.assertAlmostEqual(got, want, delta=want * 1e-9 + 1e-15, msg=text)
        self.assertIsNone(parse_drift({}))
        self.assertIsNone(parse_drift({"panel": None}))
        self.assertIsNone(parse_drift({"panel": {"stageMeta": ""}}))
        self.assertIsNone(parse_drift(None))
        self.assertAlmostEqual(parse_drift({"panel": "charge drift 4 nm"}), 4e-9)
        # the "mm" of the Z limit is not taken for a drift
        self.assertEqual(parse_drift({"panel": {"stageMeta": base}}), 0.0)

    def test_correct_unchanged_without_direction_or_drift(self):
        ro = readouts(26e-9, 0, 0, 1.0e-6)
        self.assertEqual(correct(1e-6, 2e-6, ro, None), (1e-6, 2e-6))
        self.assertEqual(correct(1e-6, 2e-6, {}, (1.0, 0.0)), (1e-6, 2e-6))
        x, y = correct(1e-6, 2e-6, ro, (0.0, 2.0))          # direction is normalised
        self.assertAlmostEqual(x, 1e-6)
        self.assertAlmostEqual(y, 1e-6)


class Direction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = Specimen()

    def check(self, pa, sa, da, pb, sb, db, n, invert_b=False, tol_deg=3.0):
        a = self.spec.frame(pa, sa[0], sa[1], da, n, seed=1)
        b = self.spec.frame(pb, sb[0], sb[1], db, n, seed=2)
        if invert_b:
            b = 1.0 - b
        ra, rb = readouts(pa, *sa, da), readouts(pb, *sb, db)
        info = estimate_direction_info([((a, ra), (b, rb))])
        self.assertIsNotNone(info["direction"], info)
        self.assertLess(angle_deg(info["direction"], n), tol_deg, info)
        return info, (a, ra), (b, rb)

    def test_same_field_4700x(self):
        n = (math.cos(math.radians(30)), math.sin(math.radians(30)))
        info, _, (b, rb) = self.check(26.4e-9, (10e-6, -5e-6), 0.2e-6, 26.4e-9, (10e-6, -5e-6), 0.6e-6, n)
        # a feature truly at stage T appears at T + d n in frame b; correct() takes it back
        T = (11e-6, -4e-6)
        app = (T[0] + 0.6e-6 * n[0], T[1] + 0.6e-6 * n[1])
        x, y = correct(*app, rb, info["direction"])
        self.assertLess(math.hypot(x - T[0], y - T[1]), 0.04e-6)

    def test_survey_against_zoom(self):
        n = (-0.6, 0.8)
        self.check(52.8e-9, (0.0, 0.0), 0.3e-6, 26.4e-9, (3e-6, 2e-6), 1.5e-6, n)

    def test_inverted_contrast(self):
        n = (0.0, -1.0)
        self.check(26.4e-9, (0.0, 0.0), 0.1e-6, 26.4e-9, (0.0, 0.0), 0.9e-6, n, invert_b=True)

    def test_decaying_drift(self):
        # the drift may fall between the frames: the displacement is then opposite to n
        n = (0.8, 0.6)
        self.check(26.4e-9, (0.0, 0.0), 1.2e-6, 26.4e-9, (0.0, 0.0), 0.4e-6, n)

    def test_small_change_gives_none(self):
        n = (1.0, 0.0)
        a = self.spec.frame(26.4e-9, 0, 0, 0.50e-6, n, seed=1)
        b = self.spec.frame(26.4e-9, 0, 0, 0.53e-6, n, seed=2)
        self.assertIsNone(estimate_direction([((a, readouts(26.4e-9, 0, 0, 0.50e-6)), (b, readouts(26.4e-9, 0, 0, 0.53e-6)))]))

    def test_no_drift_text_gives_none(self):
        n = (1.0, 0.0)
        a = self.spec.frame(26.4e-9, 0, 0, 0.1e-6, n, seed=1)
        b = self.spec.frame(26.4e-9, 0, 0, 0.9e-6, n, seed=2)
        ra, rb = readouts(26.4e-9, 0, 0, 0.1e-6, text=False), readouts(26.4e-9, 0, 0, 0.9e-6, text=False)
        self.assertIsNone(estimate_direction([((a, ra), (b, rb))]))

    def test_periodic_field_gives_none(self):
        grating = Specimen(kind="stripes")
        n = (0.0, 1.0)            # along the lines: nothing in the frame shows it
        a = grating.frame(26.4e-9, 0, 0, 0.1e-6, n, seed=1)
        b = grating.frame(26.4e-9, 0, 0, 0.9e-6, n, seed=2)
        ra, rb = readouts(26.4e-9, 0, 0, 0.1e-6), readouts(26.4e-9, 0, 0, 0.9e-6)
        self.assertIsNone(estimate_direction([((a, ra), (b, rb))]))

    def test_tracker_overview_before_and_after_focus_series(self):
        # 150x overview at the start (drift 0), survey tiles elsewhere, the overview again after the focus series
        coarse = Specimen(q=0.4e-6, n=3000, seed=3)
        n = (math.cos(math.radians(-50)), math.sin(math.radians(-50)))
        p150 = 0.127 / 150 / 1024
        tr = DriftTracker()
        self.assertIsNone(tr.add(coarse.frame(p150, 0, 0, 0.0, n, seed=1), readouts(p150, 0, 0, 0.0)))
        p2350 = 0.127 / 2350 / 1024
        for k, (sx, sy) in enumerate([(-462e-6, -131e-6), (-462e-6, -95e-6)]):
            img = coarse.frame(p2350, sx, sy, 1.4e-6, n, seed=10 + k)
            self.assertIsNone(tr.add(img, readouts(p2350, sx, sy, 1.4e-6)))   # no overlap with a pair partner yet
        got = tr.add(coarse.frame(p150, 0, 0, 1.47e-6, n, seed=2), readouts(p150, 0, 0, 1.47e-6))
        self.assertIsNotNone(got, tr.pairs)
        self.assertLess(angle_deg(got, n), 4.0, tr.pairs)
        T = (-450e-6, -120e-6)
        ro = readouts(p2350, -450e-6, -120e-6, 1.2e-6)
        x, y = tr.correct(T[0] + 1.2e-6 * n[0], T[1] + 1.2e-6 * n[1], ro)
        self.assertLess(math.hypot(x - T[0], y - T[1]), 0.1e-6)

    def test_pairs_of_a_focus_sweep_only_at_equal_focus(self):
        n = (1.0, 0.0)
        a = self.spec.frame(26.4e-9, 0, 0, 0.1e-6, n, seed=1)
        b = self.spec.frame(26.4e-9, 0, 0, 0.9e-6, n, seed=2)
        ra = readouts(26.4e-9, 0, 0, 0.1e-6, focus=0.00992)
        rb = readouts(26.4e-9, 0, 0, 0.9e-6, focus=0.00992 + 20e-6)
        info = estimate_direction_info([((a, ra), (b, rb))])
        self.assertIsNone(info["direction"])
        self.assertIn("focus differs", info["pairs"][0]["why"])
        tr = DriftTracker()
        tr.add(a, ra)
        self.assertIsNone(tr.add(b, rb))
        self.assertEqual(tr.pairs, [])

    def test_noisy_corner_registers_after_smoothing(self):
        # asic window corner at 2350x and 1 us dwell: two thin dark lines in strong noise. Undetermined with edges
        # smoothed over one pixel, determined over three; the shift is right to a third of a pixel.
        px = 0.127 / 2350 / 1024
        rng = np.random.default_rng(4)

        def corner(du, dv):
            vv, uu = np.mgrid[:768, :1024].astype(float)
            a = np.full((768, 1024), 0.5)
            a[(np.abs(uu - (880 + du)) < 3) & (vv < 660 + dv)] = 0.42
            a[(np.abs(vv - (660 + dv)) < 3) & (uu < 880 + du)] = 0.42
            return (a + rng.normal(0, 0.12, a.shape)).astype(np.float32)

        ro = readouts(px, -520e-6, -135e-6, 0.0)
        r = register(corner(0, 0), ro, corner(3, -2), ro, 3e-6)
        self.assertTrue(r["ok"])
        self.assertEqual(r["sigma_px"], 3.0)
        # content moved by +3 px in u and -2 px in v: apparent stage shift (-3 px, +2 px)
        self.assertAlmostEqual(r["shift_m"][0] / px, -3.0, delta=0.35)
        self.assertAlmostEqual(r["shift_m"][1] / px, 2.0, delta=0.35)

    def test_register_sign(self):
        # content moved by +1 um in x between the frames, no drift text needed for register itself
        n = (1.0, 0.0)
        a = self.spec.frame(26.4e-9, 0, 0, 0.0, n, seed=1)
        b = self.spec.frame(26.4e-9, 0, 0, 1.0e-6, n, seed=2)
        r = register(a, readouts(26.4e-9, 0, 0, 0), b, readouts(26.4e-9, 0, 0, 0))
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["shift_m"][0], 1.0e-6, delta=0.03e-6)
        self.assertAlmostEqual(r["shift_m"][1], 0.0, delta=0.03e-6)


if __name__ == "__main__":
    unittest.main()
