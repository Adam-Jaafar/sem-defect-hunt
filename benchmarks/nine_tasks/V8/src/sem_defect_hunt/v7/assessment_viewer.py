"""Build a standalone V7 review with separate tabs for each experimental condition."""

import argparse
from pathlib import Path
from . import viewer

NOTES = {
    "baseline": (
        "Locked controls",
        "New native cases with random initial focus and XY. The column starts with its own seeded offsets. Eight automatic actions are locked. V7 uses its original decision rules.",
    ),
    "extra": (
        "Additional tests",
        "Baseline checks on additional locked specimens R04–R06 for tasks 4, 5 and 8. Compare with the same repetition under Revised checks or Short circuit.",
    ),
    "taper": (
        "Extra taper",
        "Locked taper trials R04–R06. Compare the same repetition under Stigmation only.",
    ),
    "stig": (
        "Stigmation only",
        "Only automatic stigmation is enabled. All seven other automatic actions remain locked. Initial coordinates, focus and column offsets match the locked cases.",
    ),
    "bridge": (
        "Short circuit",
        "Extra search when the original planner produces no field and both overview edges agree. R01 informed this change. R04–R06 were reserved for comparison.",
    ),
    "dev": (
        "Gap replay",
        "One archived development case. Two saved surveys and two new detail views from the local engine. This is a targeted retry, excluded from the main result.",
    ),
    "controls": (
        "Assisted controls",
        "Matched specimens for tasks 4, 8 and 9. The standard V7 setup aligns the column and permits automatic stigmation for taper.",
    ),
    "gaptest": (
        "Fresh gaps",
        "Follow-up locked tests R07–R12. The headline is the original decision. The detail panel also shows a separate profile check on the same recorded frames.",
    ),
    "revised": (
        "Revised checks",
        "Locked controls with changes to wire breaks and electrode gaps. R01–R03 match the first tab. R04–R06 are additional specimens. These are repeated observations when the seeds match.",
    ),
    "manual": (
        "Manual taper",
        "Same three taper specimens with automatic alignment locked. Probe images estimate stigmation from the corner of the array and the contrast of the lattice. The empirical angle calibration was also revised.",
    ),
}


def build(root, out, max_bytes=22000000):
    import cv2
    import math
    from . import gap_profile
    from .controller import calibrate, centered

    images = []
    groups = []
    for folder, (label, note) in NOTES.items():
        trials = []
        for f in sorted((root / folder).glob("R??/T??/evaluator.json")):
            p = f.parent
            trials.append(viewer._episode(p, int(p.name[1:]), p.parent.name, images))
            case = trials[-1]
            if folder in ("baseline", "extra", "gaptest") and case["n"] == 8:
                row = case["grade"]
                note2 = (
                    "Original accepted"
                    if case["result"]["accepted"]
                    else "No supported detail"
                )
                if not case["result"]["accepted"]:
                    for raw in viewer._read(p, "frames"):
                        if raw["role"] != "detail" or not 6.7 < raw["hfw_um"] < 7.3:
                            continue
                        a = cv2.imread(str(p / (raw["id"] + ".png")), 0)
                        fr = calibrate(dict(raw, gray=a))
                        pt = gap_profile.residual(a, fr["pixel_um"])
                        if pt is not None:
                            err = math.dist(
                                centered(fr, *pt),
                                [row["stage_x_um"], row["stage_y_um"]],
                            )
                            note2 = f"{raw['id']} · error {err:.3f} µm"
                            break
                case["profile"] = note2
        if not trials:
            continue
        groups.append(dict(label=label, note=note, cases=trials))
    if not groups:
        raise ValueError("Missing evaluation records")
    sessions = [
        dict(title=name, log=viewer._live(root / key, images))
        for key, name in [
            ("original", "Live · original"),
            ("synchronized", "Live · faster waits"),
            ("combined", "Live · combined"),
        ]
    ]
    data = dict(
        groups=groups,
        blind=[],
        matched=[],
        sessions=sessions,
        names=list(viewer.TASKS),
        count=len(images),
    )
    tmpl = viewer.TEMPLATE.replace(
        "Inspection review", "Alignment and timing tests"
    ).replace(
        'const labels=["V7 blind tests","V7 vs V6","Live sandbox"];',
        "let study=0,runIndex=0;",
    )
    start = tmpl.index('$("tabs").replaceChildren')
    end = tmpl.index('$("summary").replaceChildren', start)
    tmpl = (
        tmpl[:start]
        + """data.blind=data.groups[study].cases;data.live=data.sessions[runIndex].log;
$("tabs").replaceChildren(...data.groups.map((g,j)=>btn(g.label,()=>{study=j;tab(0)},view===0&&study===j)),...data.sessions.map((s,j)=>btn(s.title,()=>{runIndex=j;tab(2)},view===2&&runIndex===j)));
"""
        + tmpl[end:]
    )
    start = tmpl.index('txt="These are offline tests')
    end = tmpl.index("if(a.some", start)
    tmpl = (
        tmpl[:start]
        + """txt=data.groups[study].note+" Local numerical checks only. Offline times include rendering on shared CPUs.";
"""
        + tmpl[end:]
    )
    tmpl = tmpl.replace("tab(data.blind.length?0:data.matched.length?1:2);", "tab(0);")
    tmpl = tmpl.replace(
        '["Camera time",fmt(g.capture_s)+" s"]',
        '["Specimen seed",g.seed],["Camera time",fmt(g.capture_s)+" s"]',
    )
    tmpl = tmpl.replace(
        "</style>", "#tabs{gap:5px}#tabs button{font-size:12px;padding:6px 8px}</style>"
    )
    tmpl = tmpl.replace(
        'rows("results",list)',
        'if(a.profile)list.push(["Gap profile replay",a.profile]);rows("results",list)',
    )
    viewer.render(out, data, images, tmpl, max_bytes)
    return len(images)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(build(args.records, args.output), "preview frames")
