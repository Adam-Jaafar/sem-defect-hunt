"""Cut individual visible pillar-top patches from marked detector coordinates."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def build(p):
    targets = list(csv.DictReader((p / "pillar_peaks.csv").open()))
    meta = {
        m["id"]: m
        for m in [json.loads(x) for x in (p / "frames.jsonl").read_text().splitlines()]
    }
    seen = set()
    for f in sorted({q["frame"] for q in targets}):
        a = np.asarray(Image.open(p / "frames" / (f + ".png")))
        points = [q for q in targets if q["frame"] == f]
        xy = np.array([[int(q["x_px"]), int(q["y_px"])] for q in points])
        distances = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        side = 2 * int(0.41 * np.median(distances.min(1))) + 1
        dest = p / "pillar_tops" / f
        dest.mkdir(exist_ok=True, parents=True)
        n = side // 2
        for k, q in enumerate(points):
            x, y = map(int, xy[k])
            crop = a[y - n : y + n + 1, x - n : x + n + 1]
            assert crop.shape == (side, side) and crop.dtype == np.uint16
            h = hashlib.sha256(crop.tobytes()).hexdigest()
            assert h not in seen
            seen.add(h)
            path = dest / f"{f}_peak{k + 1:04d}.png"
            Image.fromarray(crop).save(path, compress_level=1)
            assert np.array_equal(np.asarray(Image.open(path)), crop)
            q.update(
                x0=x - n,
                y0=y - n,
                x1=x + n + 1,
                y1=y + n + 1,
                side_px=side,
                patch=path.relative_to(p).as_posix(),
                split=meta[f]["split"],
                pixel_sha256=h,
            )
        print(f, len(xy), side)
    with open(p / "pillar_tops.csv", "w", newline="") as out:
        w = csv.DictWriter(out, targets[0])
        w.writeheader()
        w.writerows(targets)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
