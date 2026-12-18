"""Where to look next. order(tiles, start) returns the visiting order."""
import math


def tiles(mag, half_range, overlap=0.12, hfw_const=0.127):
    """Tile centres that cover the square +-half_range with as few frames as possible."""
    w = hfw_const / mag
    h = 0.75 * w

    def axis(f):
        n = max(1, math.ceil((2 * half_range - f * overlap) / (f * (1 - overlap))))
        return [0.0] if n == 1 else [-half_range + f / 2 + i * (2 * half_range - f) / (n - 1) for i in range(n)]
    return [(x, y) for y in axis(h) for x in axis(w)]


def raster(ts, start=(0, 0)):
    """Back and forth from one corner."""
    rows = {}
    for x, y in ts:
        rows.setdefault(round(y, 9), []).append((x, y))
    out = []
    for i, y in enumerate(sorted(rows)):
        out += sorted(rows[y], reverse=bool(i % 2))
    return out


def centre_out(ts, start=(0, 0)):
    """Closest to the centre first."""
    return sorted(ts, key=lambda t: (round(math.hypot(*t), 7), math.atan2(t[1], t[0])))


ORDERS = {'raster': raster, 'centre_out': centre_out}
