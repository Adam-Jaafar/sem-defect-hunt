"""Optional retrospective film-size check. Does not modify the acquisition record."""

import math
from statistics import median


def consensus(record):
    """Require three verified bright squares with similar sizes and overlapping footprints."""
    if record.get("task") != "unetched_film":
        raise ValueError("Film only")
    samples = []
    for step in record["steps"]:
        r = step.get("check", {})
        if not r.get("accepted") or r.get("unit") != "um" or not r.get("stage_um"):
            continue
        if step.get("reused") or any(a[0] == step["frame"] for a in samples):
            continue
        x, y = r["stage_um"]
        size = r["value"]
        if not all(map(math.isfinite, [x, y, size])) or size <= 0:
            return None
        samples.append((step["frame"], x, y, size))
    if len(samples) != 3:
        return None
    sizes = [s[3] for s in samples]
    spread = max(sizes) / min(sizes) - 1
    if spread > 0.03:
        return None

    # Require the overlap common to all three to cover at least half of the smallest square.
    def overlap(axis):
        lower = max(item[axis] - item[3] / 2 for item in samples)
        upper = min(item[axis] + item[3] / 2 for item in samples)
        return max(0.0, upper - lower)

    fraction = overlap(1) * overlap(2) / min(sizes) ** 2
    if fraction < 0.5:
        return None
    return dict(
        frames=[s[0] for s in samples],
        side_um=sizes,
        relative_span=spread,
        shared_fraction=fraction,
        median_um=median(sizes),
        status="Retrospective sizing only. Absolute position unresolved.",
    )
