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


def edge_width(img, ro, u, v, r_guess_px, rays=72):
    """20-80 % width [m] of the edge, from the profile averaged over all rays (robust to noise). None if unclear.

    Blur widens it (1.7 sigma for a Gaussian), and so does a shape that is not round.
    """
    a = img.astype(np.float32)
    r = np.arange(0, 2.0 * r_guess_px + 10, 0.25, dtype=np.float32)
    th = np.linspace(0, 2 * np.pi, rays, endpoint=False, dtype=np.float32)
    p = cv2.remap(a, (u + np.outer(np.cos(th), r)).astype(np.float32), (v + np.outer(np.sin(th), r)).astype(np.float32),
                  cv2.INTER_LINEAR).mean(axis=0)
    inside, outside = np.median(p[r < 0.4 * r_guess_px]), np.median(p[r > 1.7 * r_guess_px])
    if inside <= outside:
        return None
    q = (p - outside) / (inside - outside)
    hi, lo = np.nonzero(q < 0.8)[0], np.nonzero(q < 0.2)[0]
    hi = hi[hi > 0.4 * r_guess_px / 0.25]
    return float(r[lo[0]] - r[hi[0]]) * ro['pixel'] if len(hi) and len(lo) and lo[0] > hi[0] else None
