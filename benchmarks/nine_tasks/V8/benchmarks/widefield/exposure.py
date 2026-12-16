"""Compare exposure controls while preserving specimen grouping."""

from pathlib import Path
import csv, statistics
from screen import measure, read
import numpy as np


def compare(src, alt, dest):
    out = []
    dest.mkdir(exist_ok=True, parents=True)
    for f in sorted(alt.glob("[0-9]*/*.json")):
        p = src / f.parent.name / f.name
        if not p.exists():
            continue
        m, A = read(p)
        v, B = read(f)
        for k in ["seed", "task", "at", "uid", "center_px", "d", "specimen", "flaw"]:
            assert v[k] == m[k], (p, k)
        assert m["metrics"]["truth"] == v["metrics"]["truth"]
        assert all(v["metrics"]["defects"][0][j] for j in ["inView", "big", "sharp"])
        bb, qa, _, aok = measure(m, A)
        bb2, qb, _, bok = measure(v, B)
        assert bb == bb2
        x, y, r, b = bb
        row = dict(
            uid=m["uid"],
            task=m["task"],
            seed=m["seed"],
            orig_white_pct=100 * np.mean(A == 65535),
            low_white_pct=100 * np.mean(B == 65535),
            orig_black_pct=100 * np.mean(A == 0),
            low_black_pct=100 * np.mean(B == 0),
            orig_roi_white_pct=100 * np.mean(A[y:b, x:r] == 65535),
            low_roi_white_pct=100 * np.mean(B[y:b, x:r] == 65535),
            orig_score=qa,
            low_score=qb,
            orig_pass=aok,
            low_pass=bok,
            sec=v["timing_s"]["total"],
        )
        out.append(row)
    if not out:
        return
    with (dest / "exposure.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for t in [8, 9]:
        g = [z for z in out if z["task"] == t]
        if g:
            print(
                t,
                len(g),
                {
                    k: round(float(statistics.median([r[k] for r in g])), 4)
                    for k in list(g[0])[3:11]
                },
                "flags",
                [r["uid"] for r in g if not r["low_pass"]],
            )


if __name__ == "__main__":
    compare(Path("dataset"), Path("paired"), Path("qc"))
