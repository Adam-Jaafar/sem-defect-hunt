# Copied from Jie Fan, branch jie-hackathon3-practice-agent 90eb904, jie_practice_agent/lab/recog/cone_net.py (17 Dec, v2: angles above
# 10 degrees, network C as an evidence check). Changed: nothing.
"""Sidewall angle from 30000x pictures with Yilong's network C (branch nj/integration-v1, shared/angle_net, 17 December).

Same network, same six crops, same weighting as his cone_net.py. The weights were converted to ONNX with 16-bit numbers, so OpenCV
runs them and PyTorch is not needed. Against the original: 0.002 degrees difference at most on random input.
"""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FILE = Path(__file__).resolve().parents[1] / 'data/angle_net_C.onnx'
C = 384


@lru_cache(maxsize=1)
def load(file):
    return cv2.dnn.readNetFromONNX(str(file))


def predict(frames, file=FILE):
    """frames: 768 x 1024, 8 bit. One row per frame: angle [degrees], log of its uncertainty."""
    net, out = load(str(file)), []
    for f in frames:
        x = np.stack([f[r:r + C, c:c + C] for r in (0, 384) for c in (0, 320, 640)]).astype(np.float32)
        x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True, ddof=1) + 4)
        net.setInput(x[:, None])
        a, s = net.forward().T
        w = np.exp(-2 * s)
        out.append(((a * w).sum() / w.sum(), -.5 * math.log(w.mean())))
    return np.array(out, float).reshape(-1, 2)


def combine(p, top=8):
    """(angle [degrees], mean log uncertainty, frames used, relative spread) of the frames the network is surest about."""
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        return math.nan, math.inf, 0, math.inf
    q = p[np.argsort(p[:, 1])[:top]]
    w = np.exp(-2 * q[:, 1])
    v = float((q[:, 0] * w).sum() / w.sum())
    return v, float(q[:, 1].mean()), len(q), float(q[:, 0].std() / max(abs(v), 1e-9))


def estimate(path,frames):
    v,ls,n,spread = combine(predict(frames,file=path))
    return math.radians(v),ls,n,spread
