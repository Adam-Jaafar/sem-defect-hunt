"""find_combs on the real soimems overviews of request 06 (seeds 731, 7, 11), checked against the 1650x comb tiles of
request 03. Skipped when the frames are not on this machine (NJ_DATA, default ~/nano_jacket)."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from lab.recog.comb import PASSES, find_combs
from lab.recog.core import stage_delta
from lab.recog.gap import gap_mask, line_median_residual

ROOT = Path(os.environ.get("NJ_DATA", str(Path.home() / "nano_jacket")))
OV = ROOT / "data" / "live_captures_fable" / "06_comb_overview"
TILES = ROOT / "data" / "live_captures_fable" / "03_task_atlas"
SEEDS = ("soimems_s731", "soimems_s7", "soimems_s11")
HAVE = all((OV / s / "meta.json").exists() and (TILES / s / "meta.json").exists() for s in SEEDS)


def frames(d):
    with open(d / "meta.json") as fh:
        return {f["file"]: f for f in json.load(fh)["frames"]}


def gap_runs(g, axis):
    """Largest number of separate gap runs across the fingers in any of nine columns (rows when axis is 0)."""
    m = g if axis == 1 else g.T
    best = 0
    for c in np.linspace(0.1, 0.9, 9):
        col = m[:, int(c * (m.shape[1] - 1))].astype(np.int8)
        best = max(best, int(np.sum(np.diff(col) == 1) + col[0]))
    return best


def tile_fingers(d, f):
    """(has fingers, stage centroid of the gap pixels [m], gap fraction) of a 1650x tile."""
    a = np.asarray(Image.open(d / f["file"]))
    ro = f["readouts"]
    px = float(ro["pixel"])
    _res, base, axis = line_median_residual(a, px)
    g = gap_mask(base, px, axis)
    if g is None or not g.any():
        return False, None, 0.0
    frac = float(g.mean())
    vs, us = np.nonzero(g)
    dx, dy = stage_delta(float(us.mean()), float(vs.mean()), px)
    return (frac >= 0.15 and gap_runs(g, axis) >= 4), (ro["stage"]["x"] + dx, ro["stage"]["y"] + dy), frac


def inside(b, x, y):
    return b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1




def comb_frame(pixel_m, pitch_m, pair_gap_m=None, finger_w_m=2.0e-6, n_fingers=12, finger_l_m=60e-6,
               shape=(768, 1024), noise=0.04, seed=0):
    """pitch_m: distance between neighbouring fingers (alternating sides). pair_gap_m: when given, fingers come in
    pairs (moving finger next to its fixed finger at this gap) whose pairs repeat every pitch_m."""
    H, W = shape
    ss = 2
    yy, xx = (np.mgrid[: H * ss, : W * ss] + 0.5) / ss
    x = (xx - W / 2) * pixel_m
    y = (yy - H / 2) * pixel_m
    img = np.full((H * ss, W * ss), 0.12)
    mass = (np.abs(x) < 50e-6) & (np.abs(y) < 90e-6)
    img[mass] = 0.4
    hole = mass & (np.mod(x + 50e-6, 20e-6) < 6e-6) & (np.mod(y + 90e-6, 20e-6) < 6e-6)
    img[hole] = 0.1
    for side in (-1, 1):
        bar = (np.abs(x - side * (50e-6 + finger_l_m + 10e-6)) < 5e-6) & (np.abs(y) < 95e-6)
        img[bar] = 0.85
        for k in range(n_fingers):
            if pair_gap_m is None:
                ys = [-0.5 * (n_fingers - 1) * pitch_m + k * pitch_m]
                fixed = [k % 2 == 1]
            else:
                c = -0.5 * (n_fingers - 1) * pitch_m + k * pitch_m
                ys, fixed = [c - 0.5 * pair_gap_m, c + 0.5 * pair_gap_m], [False, True]
            for yc, fx in zip(ys, fixed):
                if fx:      # fixed finger from the bar towards the mass
                    x0, x1 = side * (50e-6 + 8e-6), side * (50e-6 + finger_l_m + 10e-6)
                else:       # moving finger from the mass outwards
                    x0, x1 = side * 50e-6, side * (50e-6 + finger_l_m)
                lo, hi = min(x0, x1), max(x0, x1)
                img[(x >= lo) & (x <= hi) & (np.abs(y - yc) < 0.5 * finger_w_m)] = 0.45
    img = img.reshape(H, ss, W, ss).mean(axis=(1, 3))
    img = ndi.gaussian_filter(img, 0.8) + np.random.default_rng(seed).normal(0, noise, (H, W))
    return np.clip(img, 0, 1).astype(np.float32)

class CombSynthetic(unittest.TestCase):
    # Layouts of the public simulator (engine mode) that the first pass alone missed: a finger pitch of 6 um at 150x and
    # sparse finger pairs 20 um apart. The synthetic frames are harsher than real ones (thin, sharp fingers), so only
    # the full set of passes is checked here; the real overviews below are found by the first pass.
    CASES = {"pitch 8.5 um, 150x": dict(pixel_m=0.127 / 150 / 1024, pitch_m=8.5e-6),
             "pitch 6 um, 150x": dict(pixel_m=0.127 / 150 / 1024, pitch_m=6e-6, n_fingers=16),
             "pairs 20 um apart, 250x": dict(pixel_m=0.127 / 250 / 1024, pitch_m=20e-6, pair_gap_m=5e-6, n_fingers=8),
             "pitch 8.5 um, 250x": dict(pixel_m=0.127 / 250 / 1024, pitch_m=8.5e-6)}

    def test_both_combs_found(self):
        for name, c in self.CASES.items():
            with self.subTest(layout=name):
                bs = find_combs(comb_frame(**c), c["pixel_m"])
                self.assertEqual(len(bs), 2, name)
                for side in (-1, 1):
                    self.assertTrue(any(inside(b, side * 85e-6, 0.0) for b in bs), name)
                self.assertFalse(any(inside(b, 0.0, 0.0) for b in bs), name)
                self.assertTrue(all(b.axis == 1 for b in bs))

    def test_no_fingers_no_box(self):
        for px in (0.127 / 150 / 1024, 0.127 / 250 / 1024):
            self.assertEqual(find_combs(comb_frame(px, 8.5e-6, n_fingers=0), px), [])
        self.assertEqual(len(PASSES), 3)


@unittest.skipUnless(HAVE, "request 03 and 06 soimems frames not on this machine")
class CombReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tiles = {}
        for s in SEEDS:
            out = []
            for name, f in sorted(frames(TILES / s).items()):
                if name.startswith(("0", "1", "2", "3", "4")) and "_ref_comb_" in name:
                    has, cen, frac = tile_fingers(TILES / s, f)
                    out.append((name, has, cen, frac, (f["readouts"]["stage"]["x"], f["readouts"]["stage"]["y"])))
            cls.tiles[s] = out

    def boxes(self, s, name):
        f = frames(OV / s)[name]
        a = np.asarray(Image.open(OV / s / name))
        ro = f["readouts"]
        return find_combs(a, float(ro["pixel"]), (ro["stage"]["x"], ro["stage"]["y"]))

    def check(self, s, name):
        bs = self.boxes(s, name)
        self.assertEqual(len(bs), 2, f"{s} {name}: {bs}")
        for b in bs:
            self.assertGreaterEqual(b.info["across_m"], 150e-6)
            self.assertEqual(b.axis, 1)
        # one comb on each side of the proof mass
        self.assertTrue(min(b.x1 for b in bs) < 0 < max(b.x0 for b in bs), f"{s} {name}")
        n_fingers = 0
        for tname, has, cen, frac, centre in self.tiles[s]:
            if has:
                n_fingers += 1
                self.assertTrue(any(inside(b, *cen) for b in bs), f"{s} {name}: fingers of {tname} at "
                                f"({cen[0] * 1e6:.1f}, {cen[1] * 1e6:.1f}) um outside {[(round(b.x0 * 1e6), round(b.x1 * 1e6), round(b.y0 * 1e6), round(b.y1 * 1e6)) for b in bs]}")
            elif frac < 0.01:
                self.assertFalse(any(inside(b, *centre) for b in bs), f"{s} {name}: empty tile {tname} inside a box")
        self.assertGreaterEqual(n_fingers, 6, f"{s}: too few tiles with fingers")

    def test_focused_overviews_150x_and_250x(self):
        for s in SEEDS:
            for name in ("004_ov150_focused_bse.png", "005_ov250_focused_bse.png"):
                with self.subTest(seed=s, frame=name):
                    self.check(s, name)

    def test_start_focus_overviews(self):
        # seeds 731 and 7: the fingers are soft stripes and still found; seed 11: blurred away, so no box at all
        for s in ("soimems_s731", "soimems_s7"):
            for name in ("001_ov150_start_bse.png", "003_ov250_start_bse.png"):
                with self.subTest(seed=s, frame=name):
                    self.check(s, name)
        for name in ("001_ov150_start_bse.png", "002_ov200_start_bse.png", "003_ov250_start_bse.png"):
            self.assertEqual(self.boxes("soimems_s11", name), [], name)


if __name__ == "__main__":
    unittest.main()
