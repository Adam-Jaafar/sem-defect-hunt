"""Make one controlled test for each physical tolerance from fixed, unscored scan backgrounds."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy import signal

from scenes import KIND, SCALE, X, Y, bump, field
from transfer import inject


def frame(name):
    im = np.asarray(Image.open(f"captures/{name}.png")).astype("f")
    ro = json.loads(Path(f"captures/{name}.json").read_text())["read"]
    p, q = np.percentile(im, [1.0, 99.7])
    return np.clip(34 + (im - p) * 133 / (q - p), 0, 239), ro["pixel"] * 1e6


def patch(a, u, v, ratio):
    # resample to fixed task scale in µm/px
    blur = (ratio**2 - 1) ** 0.5 * 0.38 if ratio > 1 else 0.0
    return ndi.map_coordinates(
        ndi.gaussian_filter(a, blur),
        [v + (Y - 47.5) * ratio, u + (X - 47.5) * ratio],
        order=1,
        mode="nearest",
    )


def crop(j, tile):
    kind = KIND[j - 1]
    flip = False
    if j in (1, 2):
        name = "mems"
        u = [144, 392, 637, 877][tile]
        v = [220, 508][j - 1]
    if j == 3:
        name = "pads" + str(tile // 2)
        u = 514
        v = [182, 585][tile % 2]
    if j in (4, 5):
        name = "fine4" if j == 4 else "fine3"
        a, px = frame(name)
        # rotate parallel conductors into a horizontal canonical direction
        flip = a[152:612, 282:742].mean(0).std() > a[152:612, 282:742].mean(1).std()
        u = 390 + 244 * (tile % 2)
        v = 344 + 236 * (tile // 2)
        if j == 5:
            u = 200 + 206 * tile
            v = 106
            flip = False
    if j in (6, 7):
        name = "lens"
        u = [288, 736][tile % 2] + (j * 2 - 13) * 35
        v = [202, 566][tile // 2]
    if j == 8:
        name = "fingers"
        u = [164, 396, 628, 860][tile]
        v = 199
    a, px = frame(name)
    b = patch(a, u, v, SCALE[kind] / px)
    return (b.T.copy() if flip else b), dict(
        source=name, u=u, v=v, scale=SCALE[kind], transpose=bool(flip), raw_scale=px
    )


def track(g, a, k):
    profile = ndi.gaussian_filter1d(np.median(a, axis=1), 0.8)
    peaks = signal.find_peaks(profile, distance=6, prominence=max(5, np.ptp(profile) * 0.27))[0]
    xx = g.uniform(32, 64)
    if k == 2:
        cy = int(min(peaks, key=lambda y: abs(y - 48)))
        # sever one line over ~0.9 µm, covering its two raised edges
        dark = signal.find_peaks(-profile, distance=6, prominence=max(5, np.ptp(profile) * 0.27))[
            0
        ]
        before = int(dark[dark < cy][-1])
        after = int(dark[dark > cy][0])
        dy = Y - cy
        cut = abs(X - xx + 0.1 * dy) < 4.2
        m = (Y > before) & (Y < after) & cut
        z = np.where(m, np.median(a[[before, after]]), a)
        z = z + 24 * bump(abs(X - xx + 0.1 * dy) - 4.2, 0.57) * (Y > before) * (Y < after)
    elif k == 3:
        # place a circular bridge with overlap onto both adjacent conductors
        pair = (peaks[:-1] + peaks[1:]) * 0.5
        ids = np.where((np.diff(peaks) >= 6) & (np.diff(peaks) <= 11))[0]
        pi = ids[np.argmin(abs(pair[ids] - 48))]
        cy = float(pair[pi])
        r = 0.53 * (peaks[pi + 1] - peaks[pi])
        d = np.hypot(X - xx, Y - cy) - r
        m = d < 0
        z = np.where(m, 137 - 1.5 * (Y - cy), a) + bump(d, 0.76) * 60
    else:
        # Place a 0.72 µm particle at the center of a physical gap
        left = peaks[peaks < 48]
        right = peaks[peaks >= 48]
        cy = float(left[-1] + right[0]) / 2
        r = 0.36 / SCALE[k]
        d = np.hypot(X - xx, Y - cy) - r
        m = d < 0
        z = np.where(m, 129 - 2 * (Y - cy), a) + bump(d, 0.74) * 64

    return z, m, np.array([xx, cy, 0.0])


def make():
    Path("work").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    out = [[], []]
    loc = []
    for j, k in enumerate(KIND, 1):
        seed = 731000 + j
        g = np.random.default_rng(seed)
        target = int(g.integers(4))
        for i in range(4):
            if j == 9:
                out[0].append((*field(g, k, i == target, False, True), k, seed, i, target))
                continue
            a, info = crop(j, i)
            loc.append(dict(task=j, field=i + 1, **info))
            if i == target:
                z, m, truth = track(g, a, k) if k in [2, 3, 6] else inject(g, a, k)
            # Identical exposure and resampling to avoid a noise cue.
            nh = g.normal(0.0, 3.4, a.shape)
            nl = g.normal(0.0, 3.0, (48, 48))
            for ctrl in (0, 1):
                pos = i == target and not ctrl
                d = ndi.gaussian_filter(z if pos else a, 0.64) + nh
                h = np.uint8(np.clip(d, 0, 255))
                lo = np.uint8(np.clip(d.reshape(48, 2, 48, 2).mean((1, 3)) + nl, 0, 255))
                ma = m.astype("u1") if pos else np.zeros_like(h)
                out[ctrl].append(
                    (
                        h,
                        lo,
                        ma,
                        h,
                        ma,
                        truth if pos else [-1.0, -1.0, 0.0],
                        k,
                        seed,
                        i,
                        -1 if ctrl else target,
                    )
                )
    for name, rows in zip(["nine", "untouched"], out):
        np.savez_compressed(
            "work/" + name + ".npz",
            **{
                k: np.array(v)
                for k, v in zip(
                    [
                        "hi",
                        "lo",
                        "mask",
                        "alt",
                        "mask2",
                        "truth",
                        "kind",
                        "seed",
                        "tile",
                        "target",
                    ],
                    zip(*rows),
                )
            },
        )
    Path("results/source_fields.json").write_text(json.dumps(loc, indent=2))
    with np.load("work/nine.npz") as positive, np.load("work/untouched.npz") as negative:
        a, b = dict(positive), dict(negative)
    for i in range(8):
        c = slice(i * 4, i * 4 + 4)
        difference = (a["hi"][c] != b["hi"][c]).any((1, 2))
        assert np.where(difference)[0].tolist() == [a["target"][i * 4]]


if __name__ == "__main__":
    make()
