"""Offline calibration experiment. Reads sample PNGs or uses generated texture."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from collections import Counter
import sys

import numpy as np
from PIL import Image
from scipy import fft, ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.image_control import Frame, Settings, optimize_sem, quality


def synthetic(seed=40):
    rng = np.random.default_rng(seed)
    a = ndi.gaussian_filter(rng.normal(size=(144, 192)), 2.3)
    return np.where(a > .03, .68, .32)


def samples():
    yield "texture", synthetic()
    for name in ("cpu_aligned", "mems_overview", "resist_bridge"):
        file = ROOT / "data" / "samples" / (name + ".png")
        if file.is_file():
            with Image.open(file) as im:
                a = np.asarray(im, float)[:768, :, :3].mean(2)
            # Average blocks of four to remove some noise in the source PNG.
            a = a.reshape(192, 4, 256, 4).mean((1, 3))
            lo, hi = np.percentile(a, [1, 99])
            yield name, .22 + .56 * np.clip((a - lo) / (hi - lo), 0, 1)


class SimulatedField:
    """Synthetic line foci and shot/read noise, with no server dependency.

    The nominal focal plane and zero stigmators are the known minimum added
    blur. The specimen PNG itself may have optical errors and nonuniformity.
    """
    true_focus = .00990

    def __init__(self, field, seed=1, noise=.019, depth_m=85e-6):
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.depth_m = depth_m
        self.count = 0
        self.shape = field.shape
        self.spectrum = fft.rfft2(field)
        h, w = field.shape
        self.u = fft.rfftfreq(w)[None, :]
        self.v = fft.fftfreq(h)[:, None]

    def __call__(self, s):
        z = (s.focus_m - self.true_focus) / self.depth_m
        astig = 4 * np.hypot(s.stig_x, s.stig_y)
        angle = .5 * np.arctan2(s.stig_y, s.stig_x)
        a = self.u * np.cos(angle) + self.v * np.sin(angle)
        b = self.v * np.cos(angle) - self.u * np.sin(angle)
        power = (.35**2 + (z + astig)**2)*a**2 + (.35**2 + (z - astig)**2)*b**2
        blurred = fft.irfft2(self.spectrum * np.exp(-2*np.pi**2*power), s=self.shape)
        mean = .5 + (blurred - .5) * s.contrast / 50 + s.brightness / 125
        measured = mean + self.noise * np.sqrt(.2 + np.clip(mean, 0, 1)) * self.rng.normal(size=self.shape)
        self.count += 1
        return Frame(self.count, s, np.rint(np.clip(measured, 0, 1) * 65535).astype('uint16'))


def focus_comparison(name, field, seed, noise):
    field_sim = SimulatedField(field, seed, noise)
    offsets = np.arange(-2, 3) * 25
    scores = [quality(field_sim(Settings(field_sim.true_focus + o * 1e-6)).image)
              for o in offsets]
    return dict(field=name, seed=seed, noise=noise,
                tenengrad_error_um=abs(int(offsets[np.argmax([s.tenengrad for s in scores])])),
                balanced_error_um=abs(int(offsets[np.argmax([s.balanced_energy for s in scores])])),
                fft_error_um=abs(int(offsets[np.argmax([s.fft_fraction for s in scores])])))


def run(name, field, seed, use_stig):
    rng = np.random.default_rng(seed)
    sim = SimulatedField(field, seed, noise=rng.uniform(.01, .035))
    start = Settings(sim.true_focus + rng.uniform(-220, 220)*1e-6,
                     float(rng.choice([-35., 0., 35.])), rng.uniform(30, 80),
                     *rng.uniform(-.18, .18, 2))
    result = optimize_sem(sim, start, correct_stig=use_stig)
    end = result.frame.actual
    row = dict(field=name, seed=seed, stigmators=use_stig, status=result.status,
               correction=result.stigmation, frames=result.frames_used,
               noise=round(sim.noise, 6),
               transitions=sum(a.actual != b.actual for a,b in zip(result.trace, result.trace[1:])))
    for prefix, s, q in (("start", start, result.trace[0].quality),
                         ("end", end, result.trace[-1].quality)):
        row.update({prefix + "_focus_error_um": round(abs(s.focus_m - sim.true_focus)*1e6, 3),
                    prefix + "_focus_m": round(s.focus_m, 10),
                    prefix + "_stig_x": round(s.stig_x, 6),
                    prefix + "_stig_y": round(s.stig_y, 6),
                    prefix + "_stig_error": round(float(np.hypot(s.stig_x, s.stig_y)), 5),
                    prefix + "_exposure_ok": q.usable_exposure,
                    prefix + "_brightness": round(s.brightness, 3),
                    prefix + "_contrast": round(s.contrast, 3)})
    return row


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=15, help="seeds per specimen")
    p.add_argument("--first-seed", type=int, default=501)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "alignment")
    args = p.parse_args()
    if args.count < 1:
        p.error("count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    trials, comparison = [], []
    for name, field in samples():
        for seed in range(args.first_seed, args.first_seed + args.count):
            for use_stig in (False, True):
                trials.append(run(name, field, seed, use_stig))
            for noise in (.015, .06):
                comparison.append(focus_comparison(name, field, seed, noise))
    save(args.output / "alignment_trials.csv", trials)
    save(args.output / "focus_metrics.csv", comparison)
    print("Offline trials with simulated errors. All outcomes, including holds, count.")
    for toggle in (False, True):
        rows = [r for r in trials if r["stigmators"] == toggle]
        print("stigmators", toggle, "n", len(rows), dict(Counter(r["status"] for r in rows)))
        for k in ("start_exposure_ok", "end_exposure_ok", "start_focus_error_um", "end_focus_error_um",
                  "start_stig_error", "end_stig_error", "frames"):
            values = [r[k] for r in rows]
            print(k, sum(values) if isinstance(values[0], bool) else round(float(np.median(values)), 4))
        print("peak_frames", max(r["frames"] for r in rows))
    for k in ("tenengrad_error_um", "balanced_error_um", "fft_error_um"):
        print(k, "exact peak", sum(r[k] == 0 for r in comparison), "/", len(comparison))


if __name__ == "__main__":
    main()
