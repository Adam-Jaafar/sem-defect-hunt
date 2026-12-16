"""SOI survey layout and detector-only checks on native grayscale images."""

from __future__ import annotations

import math
import cv2
import numpy as np
from ..v5.policy import stage
from ..v6 import circuits

PAD = "cracked_pad"
GAP = "electrode_gap"


def _squares(a, p):
    """Find uniform raised squares with a dark surround, allowing one feed line."""
    n = int(round(68 / p)) | 1
    if n < 11 or min(a.shape) < 3 * n:
        return []
    core = cv2.blur(a, (n - 4, n - 4))
    spread = np.sqrt(np.maximum(cv2.blur(a * a, (n - 4, n - 4)) - core**2, 0))
    offset = n // 2 + 5
    side = cv2.blur(a, (6, n - 8))
    top = cv2.blur(a, (n - 8, 6))
    borders = np.stack(
        [np.roll(side, s, 1) for s in (-offset, offset)]
        + [np.roll(top, s, 0) for s in (-offset, offset)]
    )
    steps = np.sort(core - borders, axis=0)
    response = steps[1:].mean(0) - 0.75 * spread
    response[:offset] = response[-offset:] = 0
    response[:, :offset] = response[:, -offset:] = 0
    found = []
    for _ in range(16):
        _, q, _, (x, y) = cv2.minMaxLoc(response)
        if q < 1:
            break
        found.append((q, x, y))
        cv2.circle(response, (x, y), n, 0, -1)
    return found


def _pads(frames):
    picks = []
    for f in frames:
        a = f["gray"].astype("f")
        for q, x, y in _squares(a, f["pixel_um"]):
            sx, sy = stage(f, x, y)
            if max(abs(sx), abs(sy)) <= 600:
                picks.append((q, sx, sy))
    uniq = []
    for q, x, y in sorted(picks, reverse=True):
        if all(math.hypot(x - u, y - v) > 44 for _, u, v in uniq):
            uniq.append((q, x, y))
    if not uniq:
        return []
    column = max(
        ([r for r in uniq if abs(r[1] - x) < 17] for _, x, _ in uniq),
        key=lambda band: (len(band), sum(r[0] for r in band)),
    )
    if len(column) < 3:
        return []
    mid = float(np.median([r[1] for r in column]))
    # Pitch is inferred from repeat spacing. A connected end pad may have low contrast.
    ys = np.sort([r[2] for r in column])
    spacing = np.diff(ys)
    usable = spacing[(spacing > 80) & (spacing < 120)]
    if len(usable) < 2:
        return []
    pitch = float(np.median(usable))
    idx = np.rint((ys - ys[0]) / pitch)
    pitch, origin = np.polyfit(idx, ys, 1)
    # Pair the six observed / inferred islands by proximity. The active pad terminates the row.
    centres = [origin + (i + 0.5) * pitch for i in range(0, round(idx[-1]) + 1, 2)]
    out = [(mid, float(y), 212.0) for y in centres if abs(y) <= 600]
    extra = [(q, x, y) for q, x, y in uniq if abs(x - mid) > 700 and ys[0] < y < ys[-1]]
    if extra:
        _, x, y = max(extra, key=lambda c: c[0])
        out.append((float(x), float(y), 109.0))
    return out


def _banks(f):
    """Locate two banks of stacked horizontal fingers, rejecting horizontal straps."""
    a = f["gray"].astype("f")
    p = f["pixel_um"]
    avg = cv2.blur(a, (17, 1))
    g = abs(np.roll(avg, 1, 0) - avg)
    g[0] = 0
    power = cv2.blur(g, (7, 19))
    if power.max() < 9:
        return []
    best = None
    for drop in (0.42, 0.34, 0.5, 0.58, 0.7, 0.25):
        _, labels, stats, centres = cv2.connectedComponentsWithStats(
            (power > power.max() * drop).astype("uint8")
        )
        regions = []
        for k, (x, y, w, h, n) in enumerate(stats[1:], start=1):
            if not (36 < w * p < 191 and 66 < h * p < 345 and n > 0.4 * w * h):
                continue
            cx, cy = centres[k]
            regions.append((cx, y + (h - 1) / 2, w, h, n))
        for x, y, w, h, n in regions:
            for u, v, b, d, m in regions:
                if not (
                    145 < (u - x) * p < 460
                    and abs(v - y) * p < 24
                    and min(h, d) > 0.65 * max(h, d)
                ):
                    continue
                score = min(n, m) * min(1, h / w, d / b) / (1 + abs(y - v) * 0.05)
                if best is None or score > best[0]:
                    best = (score, [(x, y, w, h), (u, v, b, d)])
    if not best:
        return []
    return [(*stage(f, x, y), w * p, h * p) for x, y, w, h in best[1]]


def _fingers(frames):
    layouts = [r for f in frames if (r := _banks(f))]
    if not layouts:
        return []
    fields = []
    for x, y, w, h in np.median(np.array(layouts), axis=0):
        field = float(np.clip(w + 24, 128, 168))
        n = max(2, math.ceil((h + 8) / (0.75 * field - 10)))
        shift = max(0.18 * field, (h + 8 - 0.75 * field) / 2)
        fields.append(
            [
                (float(x), float(y + off), field)
                for off in np.linspace(-shift, shift, n)
                if max(abs(x), abs(y + off)) <= 600
            ]
        )
    return [
        bank[i]
        for i in range(max(len(bank) for bank in fields))
        for bank in fields
        if i < len(bank)
    ]


def windows(surveys, task):
    if task == PAD:
        return _pads(surveys)
    if task == GAP:
        return _fingers(surveys)
    raise ValueError("Unsupported SOI task")


def _between(a, p):
    """Find an isolated positive residual in a dark horizontal gap between two ridges."""
    g = cv2.GaussianBlur(a.astype("f"), (3, 3), 0.62)
    r = max(4, round(1.35 / p))
    m = cv2.blur(g, (r | 1, 1))
    left, right = np.roll(m, r, axis=1), np.roll(m, -r, axis=1)
    high = np.maximum(left, right)
    residual = g - high
    n, labels, stats, centres = cv2.connectedComponentsWithStats(
        (residual > 14).astype("uint8")
    )
    opts = []
    for k, (x, y, w, h, area) in enumerate(stats[1:], start=1):
        if (
            min(w, h) < 2
            or max(w, h) > 2 * min(w, h)
            or area < 4
            or max(w, h) * p > 1.45
        ):
            continue
        cx, cy = centres[k]
        u, v = round(cx), round(cy)
        if min(u, a.shape[1] - u) < 2 * r or min(v, a.shape[0] - v) < r:
            continue
        lo, hi = v - r, v + r + 1
        flank = np.minimum(left[lo:hi, u], right[lo:hi, u])
        base = high[v, u]
        top = flank[:r].max() - base
        bot = flank[r + 1 :].max() - base
        if min(top, bot) < 18 or abs(float(left[v, u] - right[v, u])) > 16:
            continue
        strength = float(residual[y : y + h, x : x + w].max())
        if strength < 27:
            continue
        opts.append((strength * min(w, h) / max(w, h), cx, cy))
    return max(opts) if opts else None


def detect(gray, pixel_um, task):
    if task not in (PAD, GAP):
        raise ValueError("Unsupported SOI task")
    a = np.asarray(gray)
    if a.dtype == np.uint16:
        a = (a >> 8).astype("uint8")
    if (
        a.ndim != 2
        or a.dtype != np.uint8
        or not math.isfinite(pixel_um)
        or pixel_um <= 0
    ):
        raise ValueError("Invalid field")
    h, w = a.shape
    no = dict(accepted=False, x=w / 2, y=h / 2, reason="No supported SOI geometry")
    if task == GAP and pixel_um > 0.035:
        hit = _between(a, pixel_um)
        if hit:
            _, cx, cy = hit
            return dict(
                accepted=False,
                x=float(cx),
                y=float(cy),
                refine=True,
                reason="Isolated contrast in an electrode gap",
            )
        return no
    for c in circuits.propose(a, pixel_um, task)[:5]:
        result = circuits.verify(a, pixel_um, task, c.x, c.y)
        if result["accepted"]:
            return result
    return no
