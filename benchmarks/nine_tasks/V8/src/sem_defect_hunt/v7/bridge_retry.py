"""Exploratory short-circuit search. An edge must agree in both surveys."""

import cv2
import numpy as np
from . import wires
from .wires import detect
from ..v5.policy import stage

__all__ = ["detect", "windows"]


def edge(frame):
    a = frame["gray"].astype(np.float32)
    pitch = frame["pixel_um"]
    projection = cv2.blur(a, (1, max(5, round(57 / pitch)) | 1))
    strength = cv2.blur(abs(np.diff(projection, axis=1)), (9, 21))
    parts = cv2.connectedComponentsWithStats((strength > 8).astype(np.uint8))[2][1:]
    bands = [
        (x, y, w, h)
        for x, y, w, h, n in parts
        if 290 < h * pitch < 510 and 30 < w * pitch < 88 and n > 0.48 * h * w
    ]
    if not bands:
        return None
    x, y, _, h = max(bands, key=lambda r: r[0] + r[2] / 2)
    u, v = stage(frame, x, y + (h - 1) / 2)
    return u, v, h * pitch - 18


def windows(surveys, task):
    prior = wires.windows(surveys, task)
    if prior or task != "short_circuit" or len(surveys) != 2:
        return prior
    markers = [edge(f) for f in surveys]
    if (
        any(m is None for m in markers)
        or max(np.ptp(np.asarray(markers)[:, :2], axis=0)) > 10
    ):
        return []
    x, y, span = np.mean(markers, axis=0)
    return wires.sweep(x, y, span)
