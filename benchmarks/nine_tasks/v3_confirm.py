"""Independent confirmation after choosing the policy with fixed magnification.

This run compares the two frozen V3 configurations and V2. The synthetic
distribution stays the same. All seeds differ from the comparison panel.
"""

import argparse
from pathlib import Path

import infer
from v3_data import make_panel
from v3_policy import STOP, A, J
from v3_score import frozen_plans, make_rows, score

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["data", "score", "all"])
    args = p.parse_args()
    if args.step in ("data", "all"):
        if Path("work/confirm.npz").exists():
            raise FileExistsError("Use an empty output directory")
        make_panel("confirm", 100, 5810000)
    if args.step in ("score", "all"):
        for seed in (17, 29, 43):
            infer.cache("pre_" + str(seed), ["confirm"])
        frozen_plans("confirm")
        rows = make_rows("confirm", (STOP, A, J))
        df = score("confirm", rows)
        df.to_csv("results/confirm.csv", index=False)
        print(df.groupby(["method", "positive"])[["success", "alarm", "scans"]].sum())
