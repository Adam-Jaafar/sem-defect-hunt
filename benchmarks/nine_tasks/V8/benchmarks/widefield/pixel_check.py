"""Calibration check on complete intensity images. Uses known sites only, never supplied dimensions during fitting."""

from pathlib import Path
import json, math, sys, csv
from statistics import median
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def fit(A, task, x, y, pix):
    # Dimensions come from radial image gradients at the labeled site.
    if task in [1, 2]:
        angles = np.arange(96) * 2 * math.pi / 96
        radius = np.arange(
            1.5, min(90, x - 2, y - 2, A.shape[1] - x - 2, A.shape[0] - y - 2), 0.1
        )
        B = ndi.gaussian_filter(A, 0.7)
        M = ndi.map_coordinates(
            B,
            [
                y - 0.5 + np.sin(angles[:, None]) * radius,
                x - 0.5 + np.cos(angles[:, None]) * radius,
            ],
            order=1,
        )
        r = np.argmin(np.gradient(M, axis=1), axis=1)
        return float(2 * pix * np.median(radius[r]))
    if task in [6, 7]:
        # Each edge is the strongest transition across a strip through the reference point.
        vals = []
        for C, a, b in [(A, x, y), (A.T, y, x)]:
            line = np.median(C[round(b) - 32 : round(b) + 32], axis=0)
            diff = np.diff(ndi.gaussian_filter1d(line, 1.25))
            mid = round(a)
            edge = []
            for start, stop in [
                (max(0, mid - 100), mid - 6),
                (mid + 6, min(len(diff), mid + 100)),
            ]:
                score = (diff[start:stop] if task == 7 else -diff[start:stop]) * (
                    1 if stop < mid else -1
                )
                edge.append(start + np.argmax(score) + 1)
            vals.append(edge[1] - edge[0])
        return float(pix * np.mean(vals))
    if task == 9:
        est = []
        for v in (A.mean(axis=0), A.mean(axis=1)):
            amp = np.abs(np.fft.rfft((v - v.mean()) * np.hanning(len(v)), n=8192))
            kmin = round(8192 * pix / 0.95)
            kmax = round(8192 * pix / 0.20)
            k = kmin + np.argmax(amp[kmin:kmax])
            est.append(8192 * pix / k)
        return float(np.mean(est))


def check(root, output):
    results = []
    for p in sorted(root.glob("*/*.json")):
        m = json.loads(p.read_text())
        t = m["task"]
        if t not in (1, 2, 6, 7, 9):
            continue
        s = m["scan"]["settings"]
        pix = s["pixel"] * 1e6 * (1 + (s["wd"] - s["focus"]) / 0.04)
        img = np.asarray(Image.open(p.with_suffix(".png"))).astype(np.float32)
        est = fit(img, t, *m["center_px"], pix)
        nominal = m["d"] if t != 9 else m["metrics"]["truth"]["lattice_period"] * 1e6
        results.append(
            dict(
                uid=m["uid"],
                task=t,
                quantity="pitch" if t == 9 else "diameter" if t < 3 else "side",
                reference_um=nominal,
                image_um=est,
                abs_error_pct=abs(est / nominal - 1) * 100,
            )
        )
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    for t in [1, 2, 6, 7, 9]:
        e = [r["abs_error_pct"] for r in results if r["task"] == t]
        if e:
            print(
                t,
                len(e),
                round(median(e), 3),
                round(max(e), 3),
                sum(q <= ({2: 4, 7: 3}.get(t, 5)) for q in e),
            )


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
