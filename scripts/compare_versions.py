"""Earlier versions (read from the git history) against the DecisionAgent of this branch. Same seeds, scenes and settings. Offline.

    python scripts/compare_versions.py wires|tasks|blur|hard|reffree [runs] [first seed] [versions]

wires   the 108 runs of benchmark_decision_agent.py: one broken wire, three beams, three alignments
tasks   the six practice tasks that ask for a position, with perfect alignment
blur    the broken wire with an alignment that always leaves the same focus error
hard    the broken wire, 300 to 500 um out of focus at the start, the stage 50 to 120 um above the surface
reffree the first two with RefFreeDetector; needs the files of branch nj/integration-v1

The last column is the true blur radius at the end of the verified runs, lowest to highest. Up to 0.20 um counts as in focus.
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
from sem_defect_hunt import decision_agent as NOW  # noqa: E402
from sem_defect_hunt.alignment import AlignmentResult  # noqa: E402
from sem_defect_hunt.decision_profiles import REF_FREE, plan_for  # noqa: E402

COMMITS = {"V1": ("ea08752f", ("decision", "decision_agent")), "V2": ("af56f8a", ("decision", "decision_checks", "decision_agent")),
           "V2.1": ("cd3f92d", ("decision", "decision_checks", "decision_profiles", "decision_agent"))}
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


def old(version):
    """The decision_agent module of an earlier commit under another name, next to the shared files of today."""
    commit, parts = COMMITS[version]
    name = f"sem_defect_hunt._{version.lower().replace('.', '_')}"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
        for part in parts:
            code = subprocess.run(["git", "show", f"{commit}:src/sem_defect_hunt/{part}.py"], cwd=ROOT, capture_output=True,
                                  text=True, check=True).stdout
            code = code.replace("from .decision", f"from {name}.decision").replace("from .", "from sem_defect_hunt.")
            m = types.ModuleType(f"{name}.{part}")
            sys.modules[f"{name}.{part}"] = m
            exec(compile(code, f"{version}/{part}.py", "exec"), m.__dict__)
    return sys.modules[f"{name}.decision_agent"]


def reffree(task):
    sys.path.insert(0, str(ROOT))                                # it imports lab/ from there
    from sem_defect_hunt.reffree_detector import RefFreeDetector
    return RefFreeDetector(f"hunt-{task}")


class Defocused(B.Perfect):
    """Alignment that is perfect except for the focus."""

    def __init__(self, scene, error_um):
        super().__init__(scene)
        self.error = error_um * 1e-6

    def align_column(self, s, init_readouts=None):
        r = super().align_column(s)
        return AlignmentResult(r.focus_m + self.error, r.stig_x, r.stig_y, 50.0, 0.0, 0.0, 0)


def one(job):
    version, part, i, det, setting, first = job
    warnings.filterwarnings("ignore")
    cal, detectors = B.parts()
    if part == "reffree":
        part = "tasks" if isinstance(setting, str) else "wires"
        detectors = {det: lambda: reffree(setting if part == "tasks" else "track-crack")}
    if part == "tasks":
        s = TaskScene(setting, 1000 + first + i, defect=i % 4 != 3)
        tiles, search, zoom, border, tolerance, brief = s.tiles(), s.search_mag, s.zoom_mag, s.border(), s.tolerance, BRIEFS[setting]
        calibrator, confirm = B.Perfect(s), CONFIRM.get(det, {}).get(setting, 8.0)
    else:
        r = np.random.default_rng(1000 + first + i)              # the same draws as in benchmark_decision_agent.one
        target = None if i % 4 == 3 else (r.uniform(-6e-6, 6e-6), r.uniform(-52e-6, 52e-6))
        name, split, diagonal = setting if part in ("wires", "hard") else (setting, 0, 0)
        s = WireScene(first + i, target, split=split, diagonal=diagonal)
        if part == "hard":
            s.c["focus"] = s.surface + r.choice([-1, 1]) * r.uniform(300e-6, 500e-6)
            s.height = r.uniform(50e-6, 120e-6)
        calibrator = cal[name](s) if part in ("wires", "hard") else Defocused(s, name)
        tiles, search, zoom, border, tolerance, brief, confirm = B.TILES, B.SEARCH, B.ZOOM, B.BORDER, 0.6e-6, B.BRIEF, B.CONFIRM
    common = dict(align_at=border, confirm_snr=confirm, typical_snr=confirm * B.TYPICAL / B.CONFIRM)
    if det == "RefFreeDetector":
        common.update(confirm_snr=REF_FREE[0], typical_snr=REF_FREE[1])
    if version == "V1":
        f = old("V1").DecisionAgent(calibrator, detectors[det](), **common).find(s, tiles, search, zoom)
    else:
        module = old(version) if version in COMMITS else NOW
        detector, same = detectors[det](), part != "tasks" or "track" in setting
        if version != "V2" and part == "tasks":                  # V2.1 and later take thresholds, magnifications and trust from a table
            q = plan_for(brief, [detector])
            common.update(confirm_snr=q.confirm_snr, typical_snr=q.typical_snr, trusted=q.trusted, centre_tol_m=q.centre_tol_m)
            if version not in COMMITS:
                common.update(max_drift_m=q.max_drift_m)
            same, search, zoom, tiles = q.same_pattern, q.search_mag, q.zoom_range, s.tiles(q.search_mag)
        f = module.DecisionAgent(calibrator, detector, same_pattern=same, **common).find(s, tiles, search, zoom, brief=brief)
        zoom = min(zoom) if isinstance(zoom, tuple) else zoom
    right = s.target is not None and f.x_m is not None and np.hypot(f.x_m - s.target[0], f.y_m - s.target[1]) < tolerance
    view = 0.4 * 0.75 * 0.127 / s.c["mag"]                       # is the target in the picture, zoomed in and sharp, when the run ends?
    shown = s.target is not None and np.hypot(s.c["stageX"] - s.target[0], s.c["stageY"] - s.target[1]) < view and s.c["mag"] >= zoom / 2 \
        and s.blur_um() <= 0.2
    return dict(defect=s.target is not None, verified=bool(f.sure), right=bool(right), shown=bool(shown), blur=s.blur_um(), t=f.seconds, n=f.actions)


def table(rows, label):
    d = [r for r in rows if r["defect"]]
    e = [r for r in rows if not r["defect"]]
    ok = sum(r["verified"] and r["right"] and r["shown"] for r in d)
    bad_view = sum(r["verified"] and r["right"] and not r["shown"] for r in d)
    wrong = sum(r["verified"] and not r["right"] for r in rows)
    t, n = [r["t"] for r in rows], [r["n"] for r in rows]
    b = [r["blur"] for r in rows if r["verified"]]
    blur = f"{min(b):.2f} - {max(b):.2f}" if b else "-"
    print(f"{label:54s} {ok:4d}/{len(d):<4d} {bad_view:5d} {wrong:8d} {sum(not r['verified'] for r in d):8d}   {sum(not r['verified'] for r in e):4d}/{len(e):<4d}"
          f" {np.mean(n):5.0f} /{max(n):4d} {np.mean(t):6.0f} /{max(t):4.0f} s  {blur}", flush=True)


def main(part="wires", runs=12, first=0, versions="V1,V2,V2.1,V3"):
    cal, detectors = B.parts()
    if part == "reffree":
        settings = [(f"{b}, {c}", "RefFreeDetector", (c, x, y)) for b, x, y in (("no astigmatism", 0, 0), ("mild", -36, 0), ("strong", 60, 90))
                    for c in ("ColumnCalibrator", "perfect alignment", "DirectionalSplitCalibrator")]
        settings += [(f"{t}, RefFreeDetector", "RefFreeDetector", t) for t in TASKS]
    elif part in ("wires", "hard"):
        beams = (("no astigmatism", 0, 0), ("mild", -36, 0), ("strong", 60, 90))
        settings = [(f"{b}, {c}", "DefectDetector", (c, x, y)) for b, x, y in beams for c in ("ColumnCalibrator", "perfect alignment",
                                                                                                   "DirectionalSplitCalibrator")]
    elif part == "tasks":
        settings = [(f"{t}, {d}", d, t) for d in detectors for t in TASKS]
    else:
        settings = [(f"focus error {e} um, {d}", d, e) for d in detectors for e in (0, 20, 40, 80)]
    print(f"{part}\n{'':54s}  verified, right   verified   not       no defect,    actions      seconds       true blur")
    print(f"{'':54s} in view  not shown    WRONG  verified   not verified   mean/max     mean/max      um")
    total = defaultdict(list)
    with ProcessPoolExecutor() as pool:
        for label, d, setting in settings:
            for version in versions.split(","):
                rows = list(pool.map(one, [(version, part, i, d, setting, first) for i in range(runs)]))
                table(rows, f"{version:5s}{label}")
                total[version] += rows
    for version, rows in total.items():
        table(rows, f"{version:5s}ALL")


if __name__ == "__main__":
    main(*sys.argv[1:2], *map(int, sys.argv[2:4]), *sys.argv[4:5])
