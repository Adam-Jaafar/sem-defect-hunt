"""Verify recorded actions, score rules and uncertainty. Write an ordered per-frame ledger."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scenes import KIND, SCALE
from v3_policy import MAIN, STOP
from v3_score import ROOT


def wilson(k, n):
    z = 1.959964
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - r), min(1, c + r)


def check(df):
    assert not df.duplicated(["panel", "idx", "method"]).any()
    assert all(df.groupby(["panel", "idx"]).target_tile.nunique() == 1)
    observed = df.success.values.astype(bool)
    valid = np.where(
        df.positive == 1,
        (df.tile == df.target_tile) & (df.alarm == 1) & (df.error <= df.pass_limit),
        df.alarm == 0,
    )
    assert np.array_equal(observed, valid)
    assert (df.scans == df.visits + 1 + (df.task == 9).astype(int)).all()
    assert (df.visits.between(1, 2)).all()
    for name in ("rotation", "confirm"):
        a = df[df.panel == name].drop_duplicates(["idx"])
        assert (
            a.seed.nunique() == 1800
            and (a.groupby(["task", "positive"]).size() == 100).all()
        )
    assert not set(df[df.panel == "rotation"].seed) & set(
        df[df.panel == "confirm"].seed
    )


def frames(df):
    loc = (
        pd.read_csv(ROOT / "field_locations.csv")
        .set_index(["task", "field"])
        .to_dict("index")
    )
    for r in df.itertuples():
        observed = list(map(int, r.order.split("-")))
        assert len(observed) == r.visits and r.tile in observed
        episode = f"{r.panel}/{r.idx:04d}"
        for stage, field in (
            [("preview", f) for f in range(1, 5)]
            + [("detail" + str(j + 1), f) for j, f in enumerate(observed)]
            + ([("tilt45", r.tile)] if r.task == 9 else [])
        ):
            sample = 4 * r.idx + field - 1
            key = {"preview": "lo", "tilt45": "alt"}.get(stage, "hi")
            zx, zy, zoom = (
                (r.zx, r.zy, r.zoom) if stage == "detail1" else (47.5, 47.5, 1)
            )
            x = y = np.nan
            source = ""
            if r.panel in ("legacy", "sandbox") and r.task < 9:
                m = loc[r.task, field]
                dx, dy = (zx - 47.5) * m["scale"], (zy - 47.5) * m["scale"]
                if m["transpose"]:
                    dx, dy = dy, dx
                x, y = m["x"] - dx, m["y"] - dy
                source = m["source"]
            yield [
                episode,
                r.task,
                r.method,
                stage,
                field,
                key,
                sample,
                zx,
                zy,
                zoom,
                96 * SCALE[KIND[r.task - 1]] / zoom,
                source,
                x,
                y,
                int(r.tile == field),
            ]


def interval_summary(df):
    out = []
    for (panel, method), group in df.groupby(["panel", "method"]):
        for tag, positive in [("pass", 1), ("false_alarm", 0)]:
            q = group[group.positive == positive]
            k = int(q.success.sum() if positive else q.alarm.sum())
            n = len(q)
            row = {
                "panel": panel,
                "method": method,
                "endpoint": tag,
                "count": k,
                "n": n,
                "fraction": k / n,
            }
            if panel in ("confirm", "rotation"):
                row["lo95"], row["hi95"] = wilson(k, n)
            out.append(row)
    pd.DataFrame(out).to_csv(ROOT / "intervals.csv", index=False)
    out = []
    for panel in ["rotation", "confirm"]:
        for pos in [0, 1]:
            p = df[(df.panel == panel) & (df.positive == pos)].pivot(
                index="idx", columns="method", values="success"
            )
            for m in MAIN:
                if m not in p:
                    continue
                w = int((p[STOP] > p[m]).sum())
                l = int((p[STOP] < p[m]).sum())
                out.append(
                    [
                        panel,
                        pos,
                        m,
                        w,
                        l,
                        len(p) - w - l,
                        binomtest(w, w + l).pvalue if w + l else 1,
                    ]
                )
    pd.DataFrame(
        out,
        columns=[
            "panel",
            "positive",
            "comparator",
            "fixed_wins",
            "fixed_losses",
            "ties",
            "two_sided_p",
        ],
    ).to_csv(ROOT / "paired.csv", index=False)


def timings(df):
    rows = []
    metrics = [
        "preview",
        "rank",
        "detail1",
        "check1",
        "detail2",
        "check2",
        "select",
        "tilt",
        "measure",
        "record",
        "total",
    ]
    for file in ["timing", "timing_fixed", "timing_balanced"]:
        trials = pd.read_csv(ROOT / (file + ".csv"))
        key = ["panel", "idx", "method"]
        mm = trials.merge(df, on=key, validate="one_to_one", suffixes=("", "_ref"))
        assert len(mm) == len(trials)
        for col in ["order", "tile", "alarm", "visits", "zoom"]:
            assert (mm[col].astype(str) == mm[col + "_ref"].astype(str)).all(), (
                file,
                col,
            )
        a = mm[(mm.panel == "rotation") & (mm.positive == 1)]
        for method, sub in a.groupby("method"):
            for t in range(10):
                d = sub[sub.task == t] if t else sub
                rows.append(
                    dict(
                        run=file,
                        method=method,
                        task=t,
                        n=len(d),
                        **d[metrics].mean().to_dict(),
                        median=d.total.median(),
                        p90=d.total.quantile(0.9),
                        sum_s=d.total.sum() / 1000,
                    )
                )
    pd.DataFrame(rows).to_csv(ROOT / "steps_ms.csv", index=False)


def audit():
    df = pd.concat(
        [
            pd.read_csv(ROOT / (p + ".csv"))
            for p in ("predictions", "ablations", "confirm")
        ],
        ignore_index=True,
    )
    check(df)
    interval_summary(df)
    timings(df)
    ledger = pd.DataFrame(
        frames(df),
        columns=[
            "episode",
            "task",
            "method",
            "view",
            "field",
            "npz_array",
            "npz_index",
            "cx_px",
            "cy_px",
            "zoom",
            "width_um",
            "stage_source",
            "stage_x_um",
            "stage_y_um",
            "selected_field",
        ],
    )
    assert len(ledger) == int(4 * len(df) + df.visits.sum() + (df.task == 9).sum())
    ledger.to_csv(ROOT / "frames.csv", index=False)
    print("Verified", len(df), "decisions and", len(ledger), "frame references.")


if __name__ == "__main__":
    audit()
