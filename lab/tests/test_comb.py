"""find_combs on the real soimems overviews of request 06 (seeds 731, 7, 11), checked against the 1650x comb tiles of
request 03. Skipped when the frames are not on this machine (NJ_DATA, default ~/nano_jacket)."""

import json
import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from lab.recog.comb import find_combs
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
