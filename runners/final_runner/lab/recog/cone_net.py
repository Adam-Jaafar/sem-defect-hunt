"""Cone sidewall angle from 30000x frames with a small ResNet (trained on public-simulator frames, gpu_test/angle_net).

The network reads 1024 x 768 uint8 frames in six 384 px crops and returns per frame (angle [deg], log sigma); the answer
is the sigma-weighted mean over the most confident frames. The weights are a file outside git (``angle_net`` path).
CPU inference: a dozen frames take a few seconds with 8 threads.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

C = 384


def _modules():
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class Block(nn.Module):
        def __init__(s, a, b, st):
            super().__init__()
            s.c1 = nn.Conv2d(a, b, 3, st, 1, bias=False)
            s.b1 = nn.BatchNorm2d(b)
            s.c2 = nn.Conv2d(b, b, 3, 1, 1, bias=False)
            s.b2 = nn.BatchNorm2d(b)
            s.sk = nn.Sequential(nn.Conv2d(a, b, 1, st, bias=False), nn.BatchNorm2d(b)) if st > 1 or a != b else nn.Identity()

        def forward(s, x):
            return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            w = [64, 64, 128, 256, 512]
            s.stem = nn.Sequential(nn.Conv2d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU())
            s.body = nn.Sequential(*[m for i in range(4) for m in (Block(w[i], w[i + 1], 1 if i == 0 else 2),
                                                                     Block(w[i + 1], w[i + 1], 1))])
            s.head = nn.Linear(512, 2)

        def forward(s, x):
            return s.head(s.body(s.stem(x)).mean((2, 3)))

    return torch, Net


@lru_cache(maxsize=2)
def load(path: str):
    torch, Net = _modules()
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


def predict(path: str, frames: np.ndarray, threads: int = 8) -> np.ndarray:
    """frames: (n, 768, 1024) uint8. Returns (n, 2): angle [deg], log sigma."""
    torch, _ = _modules()
    net = load(path)
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    out = []
    try:
        with torch.no_grad():
            for i in range(0, len(frames), 8):
                x = torch.from_numpy(np.ascontiguousarray(frames[i:i + 8])).float()[:, None]
                cr = [x[:, :, r:r + C, c:c + C] for r in (0, 384) for c in (0, 320, 640)]

                def norm(k):
                    m = k.mean((2, 3), keepdim=True)
                    return (k - m) / (k.std((2, 3), keepdim=True) + 4)

                o = torch.stack([net(norm(k)) for k in cr]).float()
                w = torch.exp(-2 * o[..., 1])
                out.append(torch.stack([(o[..., 0] * w).sum(0) / w.sum(0), -0.5 * torch.log(w.mean(0))], 1).numpy())
    finally:
        torch.set_num_threads(old)
    return np.concatenate(out) if out else np.zeros((0, 2))


def estimate(path: str, frames: list, top: int = 8) -> tuple[float, float, int]:
    """(angle [rad], mean log sigma of the frames used, number used) from the ``top`` most confident frames."""
    X = np.array([f for f in frames if getattr(f, "shape", None) == (768, 1024)], dtype=np.uint8)
    if len(X) == 0:
        return float("nan"), float("inf"), 0
    p = predict(path, X)
    o = np.argsort(p[:, 1])[:top]
    w = np.exp(-2 * p[o, 1])
    return math.radians(float((p[o, 0] * w).sum() / w.sum())), float(p[o, 1].mean()), int(len(o))
