"""Sizes. diameter() fits the half-height edge on many rays, so it is finer than one pixel."""
import cv2
import numpy as np


def diameter(img, ro, u, v, r_guess_px, rays=72):
    a = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    r = np.arange(0, 2.0 * r_guess_px + 10, 0.25, dtype=np.float32)
    th = np.linspace(0, 2 * np.pi, rays, endpoint=False, dtype=np.float32)
    prof = cv2.remap(a, (u + np.outer(np.cos(th), r)).astype(np.float32), (v + np.outer(np.sin(th), r)).astype(np.float32),
                     cv2.INTER_LINEAR)
    inside = np.median(prof[:, r < 0.5 * r_guess_px])
    edges = []
    for row in prof:
        outside = np.median(row[r > 1.4 * r_guess_px])
        below = np.nonzero(row < (inside + outside) / 2)[0]
        if len(below) and below[0] > 0:
            edges.append(r[below[0]])
    if len(edges) < rays / 2:
        return None, None
    e = np.array(edges)
    good = e[np.abs(e - np.median(e)) < 0.15 * np.median(e) + 1]
    return 2 * float(good.mean()) * ro['pixel'], 2 * float(good.std() / np.sqrt(len(good))) * ro['pixel']
