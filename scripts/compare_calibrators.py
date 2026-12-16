"""Try every calibrator of the team on wires seen through an astigmatic beam. Offline.

    python scripts/compare_calibrators.py

The beam is the one measured in the sandbox on 15 December (focus series, 25 values, vertical M4 and horizontal M3 wires in one
frame): the vertical wires are sharpest 73 um away from the horizontal ones, and blur radius = 0.0054 * distance from focus.
A disc-shaped blur with these two numbers fits that series within 2 %. A stronger case, as seen in practice track-crack, is included;
there the fit is rough, so its numbers (60 and 90 um) are only an estimate. ASSUMED: one unit of a stigmator moves the line foci by
250, 400 or 800 um. This has not been measured. Calibrators that are not on this branch are skipped.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import j1

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt.alignment import ColumnCalibrator  # noqa: E402

H, W, PIXEL_UM = 384, 512, 0.127 / 2000 / 512 * 1e6


class AstigmaticSession:
    """Horizontal wires on the left and vertical ones on the right, or vertical wires only."""

    challenge = None

    def __init__(self, seed=0, split=-36.0, diagonal=0.0, both=True, unit_um=400.0):
        v, u = np.mgrid[:H, :W] * PIXEL_UM
        vertical, horizontal = (u % 1.58 < 0.8) * 0.45 + 0.2, (v % 0.73 < 0.36) * 0.45 + 0.2
        a = np.where(u < 0.48 * u.max(), horizontal, np.where(u > 0.54 * u.max(), vertical, 0.2)) if both else vertical
        self.spectrum, self.r = np.fft.fft2(a), np.random.default_rng(seed)
        self.fy, self.fx = np.fft.fftfreq(H, PIXEL_UM)[:, None], np.fft.fftfreq(W, PIXEL_UM)[None]
        self.surface, self.split, self.diagonal, self.unit = 0.0099, split, diagonal, unit_um
        self.c = dict(focus=self.surface + self.r.uniform(-50e-6, 50e-6), stigX=0.0, stigY=0.0, contrast=50.0, brightness=0.0,
                      res="512x384", dwell=1e-6, mag=2000.0, detector="bse", srot=0.0, stageX=0.0, stageY=0.0, reduced=False)
        self.frames = self.sets = 0

    def _parts(self):
        return ((self.c["focus"] - self.surface) * 1e6, self.split + self.unit * self.c["stigX"],
                self.diagonal + self.unit * self.c["stigY"])

    def blur_um(self):
        z, a, b = self._parts()
        return 0.0054 * float(np.hypot(z, np.hypot(a, b)))

    def get(self):
        return dict(self.c)

    def set(self, **v):
        self.c.update(v)
        self.sets += 1

    def wait(self, seconds):
        return None

    def readouts(self):
        c = self.c
        return dict(focus=c["focus"], mag=c["mag"], contrast=c["contrast"], brightness=c["brightness"], stigX=c["stigX"], stigY=c["stigY"],
                    detector="bse", lowVac=False, stage=dict(x=c["stageX"], y=c["stageY"], wd=self.surface + 30e-6, tilt=0.0, rot=0.0))

    def acquire(self):
        self.frames += 1
        z, a, b = self._parts()
        x = np.maximum(2 * np.pi * 0.0054 * np.hypot((z + a) * self.fx + b * self.fy, b * self.fx + (z - a) * self.fy), 1e-9)
        im = np.fft.ifft2(self.spectrum * 2 * j1(x) / x).real + self.r.normal(0, 0.06, (H, W))
        k = max(1, W // int(self.c["res"].split("x")[0]))
        im = im.reshape(H // k, k, W // k, k).mean((1, 3))
        im = (im - 0.4) * self.c["contrast"] / 50 + 0.42 + self.c["brightness"] / 95
        return (np.clip(im, 0, 1) * 65535).astype(np.uint16), self.readouts()


def calibrators():
    yield "ColumnCalibrator (baseline)", ColumnCalibrator
    try:
        from sem_defect_hunt.center_roi_alignment import CenterROICalibrator
        yield "CenterROICalibrator", CenterROICalibrator
    except ImportError:
        print("CenterROICalibrator is not on this branch: skipped")
    try:
        from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator
        yield "DirectionalSplitCalibrator", DirectionalSplitCalibrator
    except ImportError:
        print("DirectionalSplitCalibrator is not on this branch: skipped")


def main(seeds=10):
    print("Blur radius after alignment. Smaller is better; the wires need about 0.2 um.")
    for name, make in calibrators():
        for both in (True, False):
            for split, diagonal in ((-36.0, 0.0), (60.0, 90.0)):
                for unit in (250.0, 400.0, 800.0):
                    blur, n = [], []
                    for seed in range(seeds):
                        s = AstigmaticSession(seed, split, diagonal, both, unit)
                        before = s.blur_um()
                        try:
                            r = make().align_column(s, init_readouts={**s.readouts(), **s.get()})
                            s.set(focus=r.focus_m, stigX=r.stig_x, stigY=r.stig_y)
                            blur.append(s.blur_um())
                        except Exception as e:  # a failed alignment leaves the start blur
                            print(f"   {name}: {type(e).__name__}: {e}")
                            blur.append(before)
                        n.append(s.frames)
                    print(f"{name:30s} {'both directions' if both else 'vertical only  '}  {'mild  ' if not diagonal else 'strong'}  "
                          f"1 unit = {unit:3.0f} um   median {np.median(blur):.2f}  worst {max(blur):.2f} um   "
                          f"within 0.2: {sum(b <= 0.2 for b in blur)}/{seeds}   frames {np.median(n):.0f}")


if __name__ == "__main__":
    main()
