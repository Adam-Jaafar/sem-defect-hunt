"""Line-focus astigmatism (LFA) calibration check from scripts/sandbox_concerns_probe.py lfa.

For every run (specimen, seed, scan rotation) and stigmator error (size |A|, direction phi): the measured
line-focus positions (sharpest of the frames around each predicted line focus, parabolic refinement),
k = half distance / |A|, the orientation at the lower line focus against the model
theta = 90 - phi / 2 (+ srot), and the v2.2 estimate (`line_foci` + `stig_from_line_foci` on the same
frames) against the true error.

    PYTHONPATH=src python report/alignment/sandbox/lfa_analysis.py

Writes data/concerns/lfa_table.md and data/concerns/lfa_analysis.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sem_defect_hunt.prepared_alignment import LfaModel, Sample, line_foci, stig_from_line_foci  # noqa: E402

SRC = ROOT / "outputs" / "sandbox" / "concerns"
DATA = HERE / "data" / "concerns"


def angdiff(a: float, b: float) -> float:
    return (a - b + 90.0) % 180.0 - 90.0


def peak(fr: list[dict]) -> tuple[float, dict]:
    fr = sorted(fr, key=lambda f: f["df_um"])
    k = int(np.argmax([f["score"] for f in fr]))
    x = fr[k]["df_um"]
    if 0 < k < len(fr) - 1:
        y = np.log([fr[k - 1]["score"], fr[k]["score"], fr[k + 1]["score"]])
        d = y[0] - 2 * y[1] + y[2]
        if d < 0:
            x += 0.5 * (y[0] - y[2]) / d * (fr[k + 1]["df_um"] - fr[k]["df_um"])
    return float(x), fr[k]


def analyse(run: dict, model: LfaModel) -> list[dict]:
    out = []
    focus0 = run["reference"]["focus"]
    for amp, phi in {(f["amp"], f["phi"]) for f in run["frames"]}:
        fr = [f for f in run["frames"] if f["amp"] == amp and f["phi"] == phi]
        lo, f_lo = peak([f for f in fr if f["df_um"] < 0])
        hi, _ = peak([f for f in fr if f["df_um"] > 0])
        theta_pred = model.offset_deg + model.sign * phi / 2 - model.srot_coupling * np.degrees(run["srot"])
        samples = [Sample(focus0 + f["df_um"] * 1e-6, f["theta"], f["ratio"], f["score"]) for f in fr]
        lf = line_foci(samples)
        true = np.array([amp * np.cos(np.radians(phi)), amp * np.sin(np.radians(phi))])
        rec = {"amp": amp, "phi": phi, "low_um": lo, "high_um": hi, "k_um": (hi - lo) / 2 / amp,
               "mid_um": (lo + hi) / 2, "theta_low": f_lo["theta"], "ratio_low": f_lo["ratio"],
               "theta_err": angdiff(f_lo["theta"], theta_pred),
               "ratio_mid": next(f["ratio"] for f in fr if f["df_um"] == 0.0)}
        if lf is not None:
            est = np.array(stig_from_line_foci(lf, model, run["srot"]))
            rec.update(est=est.tolist(), residual=float(np.hypot(*(est - true))),
                       dir_err=float(angdiff(np.degrees(np.arctan2(est[1], est[0])) / 2, phi / 2) * 2))
        else:
            rec.update(est=None, residual=float("nan"), dir_err=float("nan"))
        out.append(rec)
    return sorted(out, key=lambda r: (r["amp"], r["phi"]))


def main() -> None:
    d = json.loads((SRC / "lfa.json").read_text(encoding="utf-8"))
    model = LfaModel()
    lines = ["| Specimen | Seed | srot (rad) | Errors | k (µm per unit), median [range] | Midpoint (µm), median [range] | "
             "Orientation error (deg), median abs [max] | v2.2 estimate: direction error (deg), median abs | "
             "residual / |A|, median [max] | Found |",
             "|---|---:|---:|---:|---|---|---|---:|---|---:|"]
    res = []
    for run in d["runs"]:
        rows = analyse(run, model)
        res.append({k: run[k] for k in ("specimen", "seed", "srot")} | {"rows": rows})
        k = np.array([r["k_um"] for r in rows])
        mid = np.array([r["mid_um"] for r in rows])
        te = np.abs([r["theta_err"] for r in rows])
        found = [r for r in rows if r["est"] is not None]
        rel = np.array([r["residual"] / r["amp"] for r in found]) if found else np.array([np.nan])
        de = np.abs([r["dir_err"] for r in found]) if found else np.array([np.nan])
        lines.append(f"| {run['specimen']} | {run['seed']} | {run['srot']:.1f} | {len(rows)} | {np.median(k):.0f} "
                     f"[{k.min():.0f}, {k.max():.0f}] | {np.median(mid):+.0f} [{mid.min():+.0f}, {mid.max():+.0f}] | "
                     f"{np.median(te):.0f} [{te.max():.0f}] | {np.nanmedian(de):.0f} | {np.nanmedian(rel):.2f} "
                     f"[{np.nanmax(rel):.2f}] | {len(found)} / {len(rows)} |")
    detail = ["", "| Run | |A| | phi | Line foci (µm) | k | theta low (meas / pred) | ratio low / mid | v2.2 estimate | residual |",
              "|---|---:|---:|---|---:|---|---|---|---:|"]
    for r0 in res:
        for r in r0["rows"]:
            pred = r["theta_low"] - r["theta_err"]
            est = "none" if r["est"] is None else f"({r['est'][0]:+.2f}, {r['est'][1]:+.2f})"
            detail.append(f"| {r0['specimen']} s{r0['seed']} srot {r0['srot']:.1f} | {r['amp']:.2f} | {r['phi']} | "
                          f"{r['low_um']:+.0f} / {r['high_um']:+.0f} | {r['k_um']:.0f} | {r['theta_low']:+.0f} / {pred:+.0f} | "
                          f"{r['ratio_low']:.2f} / {r['ratio_mid']:.2f} | {est} | {r['residual']:.3f} |")
    DATA.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines + detail) + "\n"
    (DATA / "lfa_table.md").write_text(text, encoding="utf-8")
    (DATA / "lfa_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
