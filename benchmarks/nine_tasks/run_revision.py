"""Prepare the nine-task revision from an existing benchmark run, using local files only."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from intent import MODES, SEEDS

root = Path(__file__).resolve().parent
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def run(script, *args):
    subprocess.run([sys.executable, str(root / script), *args], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit", action="store_true", help="Train all nine new policies instead of loading them."
    )
    args = parser.parse_args()
    if not Path("results/trials.csv").is_file() or not Path("work/test_nav.npz").is_file():
        raise SystemExit("First run reproduce.py as described in REVISION.md.")
    if Path("results/revised.csv").exists() or list(Path("work").glob("*_scores.npz")):
        raise SystemExit("Use a clean benchmark folder without previous revision results.")
    if not Path("work/train.npz").is_file():
        run("scenes.py", "train")
    run("revision_data.py")
    if args.fit:
        if list(Path("checkpoints").glob("*.pt")):
            raise SystemExit("Existing checkpoints found. Use a new directory or omit --fit.")
        run("revision_data.py", "targets")
        for name in MODES:
            run("intent.py", name)
    else:
        for name in MODES:
            for seed in SEEDS:
                if not Path(f"checkpoints/{name}_{seed}.pt").exists():
                    raise FileNotFoundError(
                        "Missing revision weights. Copy checkpoints/ or pass --fit."
                    )
    for tag in ["nav", "cv"] + [f"{m}_{s}" for m in ("base", "pre") for s in SEEDS]:
        run("infer.py", tag, "fresh", "rough")
    run("intent_scores.py")
    run("compare_intent.py")
    run("test_revision.py")


if __name__ == "__main__":
    main()
