"""Paired proxy for lower sampling and shorter dwell. This does not simulate an SEM transfer function."""

import json
from pathlib import Path

import numpy as np

from v3_policy import (
    CENTER,
    STOP,
    A,
    Inspector,
    J,
    Navigator,
    crop_pose,
    cuts_all,
    decide,
)
from v3_score import inputs, score, standard_arrays, task_for


def degrade(previews, spatial, noise, seed=461213):
    a = previews.astype("f")
    if spatial:
        a = a.reshape(-1, 24, 2, 24, 2).mean((2, 4))
    if noise:
        a += np.random.default_rng(seed).normal(0, 10, a.shape)
    if spatial:
        a = a.repeat(2, axis=1).repeat(2, axis=2)
    return np.uint8(np.clip(np.rint(a), 0, 255))


def experiment(fixed=False):
    policy = STOP if fixed else A
    data = inputs("rotation")
    nav = Navigator()
    net = Inspector(J)
    arrays = standard_arrays("rotation", "pre")
    second_id = np.cumsum(data["kind"] == 7) - 1
    cuts = cuts_all()
    rim = json.loads(Path("checkpoints/rim.json").read_text())
    records = []
    for label, spatial, noise in [
        ("spatial", True, False),
        ("noise", False, True),
        ("combined", True, True),
    ]:
        low = degrade(data["lo"], spatial, noise)
        plans = nav.plan_batch(low.reshape(-1, 4, 48, 48), data["kind"][::4])
        for i, route in enumerate(plans):
            t = task_for("rotation", i)

            def fetch(field, pose, tilt, i=i):
                ix = i * 4 + field
                if tilt:
                    alt = second_id[ix]
                    return (
                        data["alt"][ix],
                        arrays["second"][alt],
                        arrays["second_score"][alt],
                    )
                img = data["hi"][ix]
                if pose == CENTER:
                    return img, arrays["main"][ix], arrays["main_score"][ix]
                view = crop_pose(img, pose)
                return view, *net.base.segment(view[None], data["kind"][ix : ix + 1])

            out = decide(policy, t, route, fetch, cuts[policy, t], rim)
            records.append(dict(panel="rotation", idx=i, variant=label, **out))
        print(label, len(records), flush=True)
    df = score("rotation", records)
    df.to_csv(
        "results/sensitivity_fixed.csv" if fixed else "results/sensitivity.csv",
        index=False,
    )
    print(
        df.groupby(["variant", "positive"])[
            ["first", "visited", "success", "alarm", "scans"]
        ].sum()
    )


if __name__ == "__main__":
    import sys

    experiment("--fixed" in sys.argv)
