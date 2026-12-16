"""V1 (commit ea08752f, read from the git history) against the DecisionAgent of this branch. Same seeds, scenes and settings. Offline.

    python scripts/compare_versions.py wires|tasks|blur [runs]

wires   the 108 runs of benchmark_decision_agent.py: one broken wire, three beams, three alignments
tasks   the six practice tasks that ask for a position, with perfect alignment
blur    the broken wire with an alignment that always leaves the same focus error
In every fourth run there is no defect. Seconds are simulated: 1.3 s for a full frame, 0.1 s for a control change (assumed).
"""
import subprocess
import sys
import types
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import benchmark_decision_agent as B  # noqa: E402
from decision_scene import TASKS, TaskScene, WireScene  # noqa: E402
from sem_defect_hunt import decision_agent as V2  # noqa: E402
from sem_defect_hunt.alignment import AlignmentResult  # noqa: E402

V1_COMMIT = "ea08752f"
BRIEFS = {
    "particle-find": "Find the centre of the large loose particle on the sample.",
    "pad-crack": "Find the middle of a narrow crack in a gold contact pad on the MEMS sensor.",
    "track-crack": "Find the centre of a complete break in a wire on the fourth metal layer (M4).",
    "track-short": "Find the centre of a metal particle that connects two neighbouring wires on the third metal layer (M3).",
    "patch-etched": "Find the centre of a square on the metalens where both the film and the pillars are missing.",
    "gap-particle": "Find the centre of a particle smaller than 1 um in a gap between the fingers of the MEMS sensor.",
}
# Between the scores with and without a defect, read off seeds 0 to 5. The runs below use seeds from 1000 on.
CONFIRM = {
    "DefectDetector": {"particle-find": 2.2, "pad-crack": 3.0, "track-crack": 3.0, "track-short": 3.0, "patch-etched": 1.6, "gap-particle": 1.5},
    "VoidAndDefectDetector": {"particle-find": 8.0, "pad-crack": 10.0, "track-crack": 3.0, "track-short": 3.0, "patch-etched": 8.0,
                              "gap-particle": 2.3},
}


def v1():
    """The module of V1 under another name, next to the shared files of today."""
    name = "sem_defect_hunt._v1"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
        for part in ("decision", "decision_agent"):
            code = subprocess.run(["git", "show", f"{V1_COMMIT}:src/sem_defect_hunt/{part}.py"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout
            code = code.replace("from .decision import", f"from {name}.decision import").replace("from .", "from sem_defect_hunt.")
            m = types.ModuleType(f"{name}.{part}")
            sys.modules[f"{name}.{part}"] = m
            exec(compile(code, f"v1/{part}.py", "exec"), m.__dict__)
    return sys.modules[f"{name}.decision_agent"]


class Defocused(B.Perfect):
    """Alignment that is perfect except for the focus."""

    def __init__(self, scene, error_um):
        super().__init__(scene)
        self.error = error_um * 1e-6

    def align_column(self, s, init_readouts=None):
        r = super().align_column(s)
        return AlignmentResult(r.focus_m + self.error, r.stig_x, r.stig_y, 50.0, 0.0, 0.0, 0)


def one(job):
    version, part, i, det, setting = job
    warnings.filterwarnings("ignore")
    cal, detectors = B.parts()
    if part == "tasks":
        s = TaskScene(setting, 1000 + i, defect=i % 4 != 3)
        tiles, search, zoom, border, tolerance, brief = s.tiles(), s.search_mag, s.zoom_mag, s.border(), s.tolerance, BRIEFS[setting]
        calibrator, confirm = B.Perfect(s), CONFIRM[det][setting]
    else:
        r = np.random.default_rng(1000 + i)                      # the same draws as in benchmark_decision_agent.one
        target = None if i % 4 == 3 else (r.uniform(-6e-6, 6e-6), r.uniform(-52e-6, 52e-6))
        name, split, diagonal = setting if part == "wires" else (setting, 0, 0)
        s = WireScene(i, target, split=split, diagonal=diagonal)
        calibrator = cal[name](s) if part == "wires" else Defocused(s, name)
        tiles, search, zoom, border, tolerance, brief, confirm = B.TILES, B.SEARCH, B.ZOOM, B.BORDER, 0.6e-6, B.BRIEF, B.CONFIRM
    common = dict(align_at=border, confirm_snr=confirm, typical_snr=confirm * B.TYPICAL / B.CONFIRM)
    if version == "V1":
        f = v1().DecisionAgent(calibrator, detectors[det](), **common).find(s, tiles, search, zoom)
    else:
        f = V2.DecisionAgent(calibrator, detectors[det](), same_pattern=part != "tasks" or "track" in setting, **common).find(
            s, tiles, search, zoom, brief=brief)
    right = s.target is not None and f.x_m is not None and np.hypot(f.x_m - s.target[0], f.y_m - s.target[1]) < tolerance
    view = 0.4 * 0.75 * 0.127 / s.c["mag"]                       # is the target in the picture, zoomed in and sharp, when the run ends?
    shown = s.target is not None and np.hypot(s.c["stageX"] - s.target[0], s.c["stageY"] - s.target[1]) < view and s.c["mag"] >= zoom / 2 \
        and s.blur_um() <= 0.2
    return dict(defect=s.target is not None, verified=bool(f.sure), right=bool(right), shown=bool(shown), t=f.seconds, n=f.actions)


def table(rows, label):
    d = [r for r in rows if r["defect"]]
    e = [r for r in rows if not r["defect"]]
    ok = sum(r["verified"] and r["right"] and r["shown"] for r in d)
    bad_view = sum(r["verified"] and r["right"] and not r["shown"] for r in d)
    wrong = sum(r["verified"] and not r["right"] for r in rows)
    t, n = [r["t"] for r in rows], [r["n"] for r in rows]
    print(f"{label:54s} {ok:4d}/{len(d):<4d} {bad_view:5d} {wrong:8d} {sum(not r['verified'] for r in d):8d}   {sum(not r['verified'] for r in e):4d}/{len(e):<4d}"
          f" {np.mean(n):5.0f} /{max(n):4d} {np.mean(t):6.0f} /{max(t):4.0f} s", flush=True)


def main(part="wires", runs=12):
    cal, detectors = B.parts()
    if part == "wires":
        beams = (("no astigmatism", 0, 0), ("mild", -36, 0), ("strong", 60, 90))
        settings = [(f"{b}, {c}", "DefectDetector", (c, x, y)) for b, x, y in beams for c in ("ColumnCalibrator", "perfect alignment",
                                                                                                   "DirectionalSplitCalibrator")]
    elif part == "tasks":
        settings = [(f"{t}, {d}", d, t) for d in detectors for t in TASKS]
    else:
        settings = [(f"focus error {e} um, {d}", d, e) for d in detectors for e in (0, 20, 40, 80)]
    print(f"{part}\n{'':54s}  verified, right   verified   not       no defect,    actions      seconds")
    print(f"{'':54s} in view  not shown    WRONG  verified   not verified   mean/max     mean/max")
    total = defaultdict(list)
    with ProcessPoolExecutor() as pool:
        for label, d, setting in settings:
            for version in ("V1", "V2"):
                rows = list(pool.map(one, [(version, part, i, d, setting) for i in range(runs)]))
                table(rows, f"{version}  {label}")
                total[version] += rows
    for version, rows in total.items():
        table(rows, f"{version}  ALL")


if __name__ == "__main__":
    main(*sys.argv[1:2], *map(int, sys.argv[2:3]))
