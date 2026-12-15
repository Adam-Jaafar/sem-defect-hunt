"""Build two unseen panels and the original frozen teacher targets in a new work folder."""

import sys
from pathlib import Path

import numpy as np

import scenes


def unseen():
    # Original generator and test-time angles. All seeds are outside the earlier blocks.
    for name, start, noisy, n in [("fresh", 910001, False, 80), ("rough", 920001, True, 64)]:
        p = Path("work") / (name + ".npz")
        if p.exists():
            continue
        records = []
        for k in range(8):
            for i in range(n):
                seed = start + 1000 * k + i
                rng = np.random.default_rng(seed)
                target = int(rng.integers(4))
                for tile in range(4):
                    records.append(
                        (*scenes.field(rng, k, tile == target, noisy, True), k, seed, tile, target)
                    )
        np.savez(
            p,
            **{
                k: np.array(v)
                for k, v in zip(
                    ["hi", "lo", "mask", "alt", "mask2", "truth", "kind", "seed", "tile", "target"],
                    zip(*records),
                )
            },
        )
        print(name, len(records), flush=True)


def targets():
    import torch

    from train import load, view

    # No evaluation fields are used in training.
    t = load("jepa").teacher.eval()
    with torch.no_grad(), np.load("work/train.npz") as d:
        feats = torch.cat([t(view(x))[-1] for x in torch.from_numpy(d["hi"]).split(32)])
        mu = feats.mean((0, 2, 3), keepdim=True)
        sd = feats.std((0, 2, 3), keepdim=True).clamp_min(0.05)
        np.save("work/teacher.npy", ((feats - mu) / sd).clamp(-5, 5).numpy())
        print("Training targets", feats.shape, flush=True)


if __name__ == "__main__":
    if "targets" in sys.argv:
        targets()
    else:
        unseen()
