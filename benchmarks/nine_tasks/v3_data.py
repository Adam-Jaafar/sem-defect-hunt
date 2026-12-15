"""Generate independent, locked positive and negative search episodes and blinded contact sheets."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

from final_cases import crop, track
from final_cases import make as make_reference
from scenes import KIND, field
from transfer import inject


def pack(tag, rows):
    keys = [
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
    ]
    arrays = {k: np.asarray(v) for k, v in zip(keys, zip(*rows))}
    np.savez(f"work/{tag}.npz", **arrays)


def make_panel(tag="rotation", n=100, start=3610000, transfer=False, stress=False):
    """Two independent arms matched by task. Transfer negatives retain identical pixels outside each insertion."""
    rows = []
    fixed = (
        {(t, i): crop(t, i)[0] for t in range(1, 9) for i in range(4)}
        if transfer
        else {}
    )
    for t, k in enumerate(KIND, 1):
        if t == 9 and transfer:
            break
        for rep in range(n):
            for negative in (0, 1):
                seed = start + t * 10000 + rep * 2 + (0 if transfer else negative)
                g = np.random.default_rng(seed)
                choice = int(g.integers(4))
                target = -1 if negative else choice
                for i in range(4):
                    if not transfer:
                        z = field(g, k, i == target, stress, True)
                    else:
                        a = fixed[t, i]
                        if i == choice:
                            altered, m, truth = (
                                track(g, a, k) if k in (2, 3, 6) else inject(g, a, k)
                            )
                        use = i == target
                        sharp = nd.gaussian_filter(
                            altered if use else a, 0.64
                        ) + g.normal(0, 3.4, a.shape)
                        hi = np.clip(sharp, 0, 255).astype("u1")
                        lo = np.clip(
                            sharp.reshape(48, 2, 48, 2).mean((1, 3))
                            + g.normal(0, 3.0, (48, 48)),
                            0,
                            255,
                        ).astype("u1")
                        mask = m.astype("u1") if use else np.zeros_like(hi)
                        z = (
                            hi,
                            lo,
                            mask,
                            hi,
                            mask,
                            truth if use else [-1.0, -1.0, 0.0],
                        )
                    rows.append((*z, k, seed, i, target))
    pack(tag, rows)


def blind():
    dest = Path("blind")
    dest.mkdir(exist_ok=True)
    lo = np.load("work/rotation.npz")["lo"].reshape(-1, 4, 48, 48)
    g = np.random.default_rng(199671)
    with open("results/mapping.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["task", "card", "idx"])
        for t in range(1, 10):
            ids = g.permutation(200) + (t - 1) * 200
            for n in range(4):
                im = Image.new("L", (5 * 260, 10 * 74), 240)
                d = ImageDraw.Draw(im)
                font = ImageFont.load_default(size=12)
                for i in range(50):
                    card = n * 50 + i
                    ix = ids[card]
                    w.writerow([t, card + 1, ix])
                    x, y = (i % 5) * 260, (i // 5) * 74
                    d.text((x + 1, y + 26), f"{card + 1:03}", fill=0, font=font)
                    for a in range(4):
                        im.paste(
                            Image.fromarray(lo[ix, a]).resize((55, 55)),
                            (x + 25 + 57 * a, y + 9),
                        )
                    d.line((x + 255, y, x + 255, y + 74), 95)
                im.save(dest / f"T{t}_{n + 1}.png")


if __name__ == "__main__":
    for p in ("work", "results"):
        Path(p).mkdir(exist_ok=True)
    make_panel()
    blind()
    print("Blind sheets ready", flush=True)
    make_panel("sandbox", 20, 3910000, transfer=True)
    print("Transfer ready", flush=True)
    make_reference()
    with np.load("work/nine.npz") as a, np.load("work/untouched.npz") as b:
        np.savez(
            "work/legacy.npz", **{k: np.concatenate([a[k], b[k]]) for k in a.files}
        )
