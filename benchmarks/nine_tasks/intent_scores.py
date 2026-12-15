"""Compute preview decisions without accessing truth, high resolution, or unvisited views."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from intent import MODES, SEEDS, get

SPLITS = ("nullval", "fresh", "rough", "test", "stress", "blank", "composite", "control")


def stats(x):
    # Effective rank of centered image embeddings using the singular-value entropy.
    centered = x - x.mean(0)
    vals = torch.linalg.svdvals(centered)
    p = vals / vals.sum().clamp_min(1e-9)
    rank = torch.exp(-(p * p.clamp_min(1e-10).log()).sum())
    return float(rank), float(centered.square().sum() / x.square().sum().clamp_min(1e-8))


@torch.inference_mode()
def score(mode, seed):
    dest = Path(f"work/{mode}_{seed}_scores.npz")
    if dest.exists():
        return
    net = get(mode, seed)
    net(torch.zeros(4, 48, 48), torch.zeros(4, dtype=torch.long))
    out = {}
    for s in SPLITS:
        if not Path(f"work/{s}.npz").is_file():
            if s in ("composite", "control"):
                continue
            raise FileNotFoundError(s)
        with np.load(f"work/{s}.npz") as d:
            x = torch.from_numpy(d["lo"])
            k = torch.from_numpy(d["kind"])
        scores = []
        embeddings = []
        t = time.monotonic()
        for a, b in zip(x.split(48), k.split(48)):
            sc, _, h, _ = net(a, b)
            scores.append(sc.numpy())
            if s == "fresh":
                embeddings.append(h.mean((2, 3)))
        out[s] = np.concatenate(scores)
        out[s + "_time"] = time.monotonic() - t
        if embeddings:
            out["rank"], out["centered"] = stats(torch.cat(embeddings))
    print(
        mode,
        seed,
        "rank",
        out["rank"],
        "time",
        sum(v for k, v in out.items() if k.endswith("_time")),
        flush=True,
    )
    np.savez(dest, **out)


if __name__ == "__main__":
    for mode in sys.argv[1:] or MODES:
        for seed in SEEDS:
            score(mode, seed)
