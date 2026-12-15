"""Uncached one-thread process timing, including startup and stored-choice replay."""

import time

T0 = time.perf_counter()
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from v3_policy import MAIN, STOP, G, Inspector
from v3_score import ROOT, inputs, task_for, visual_pairs


def cold(method):
    ready = time.perf_counter()
    scenes = inputs("legacy")
    vis = visual_pairs("legacy") if method == G else {}
    data = time.perf_counter()
    model = Inspector(method)
    loaded = time.perf_counter()
    for i in range(9):
        model.replay(i + 1, scenes, i, vis.get(i))
    done = time.perf_counter()
    print(
        json.dumps(
            {
                "method": method,
                "imports": ready - T0,
                "data": data - ready,
                "load": loaded - data,
                "decisions": done - loaded,
                "total": done - T0,
            }
        )
    )


def fixed():
    rng = np.random.default_rng(638317)
    model = Inspector(STOP)
    model.replay(1, inputs("legacy"), 0)
    rows = []
    for panel in ("rotation", "sandbox", "legacy"):
        data = inputs(panel)
        indices = np.arange(len(data["lo"]) // 4)
        if panel == "rotation":
            indices = indices[::2]
        if panel == "sandbox":
            indices = indices[::8]
        rng.shuffle(indices)
        for i in indices:
            r, elapsed = model.replay(task_for(panel, i), data, i)
            rows.append(dict(panel=panel, idx=i, **r, **elapsed))
    pd.DataFrame(rows).to_csv(ROOT / "timing_fixed.csv", index=False)


def balanced():
    """Each model sees the same 10 cases per task, shuffled in each round."""
    rng = np.random.default_rng(147033)
    models = {m: Inspector(m) for m in (*MAIN, STOP)}
    data = inputs("rotation")
    vis = visual_pairs("rotation")
    order = np.concatenate(
        [np.sort(rng.choice(100, 10, replace=False)) * 2 + t * 200 for t in range(9)]
    )
    rng.shuffle(order)
    warm = inputs("legacy")
    for model in models.values():
        model.replay(1, warm, 0, [0, 1])
    records = []
    for i in order:
        for m in rng.permutation(list(models)):
            r, elapsed = models[m].replay(task_for("rotation", i), data, i, vis[i])
            records.append(dict(panel="rotation", idx=i, **r, **elapsed))
    pd.DataFrame(records).to_csv(ROOT / "timing_balanced.csv", index=False)
    out = []
    for method in (*MAIN, STOP):
        begin = time.perf_counter()
        report = json.loads(
            subprocess.check_output([sys.executable, __file__, "cold", method])
        )
        report["wall_process"] = time.perf_counter() - begin
        out.append(report)
    pd.DataFrame(out).to_csv(ROOT / "cold.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "fixed":
        fixed()
    elif sys.argv[1] == "balanced":
        balanced()
    elif sys.argv[1] == "cold":
        cold(sys.argv[2])
    else:
        raise ValueError("Expected fixed, balanced, or cold")
