"""Re-image the sandbox cases where v2.1 did worse than the provider, for visual inspection.

    PYTHONPATH=src python scripts/sandbox_screenshots.py

Cases are picked from report/alignment/sandbox/data/<run>/trials.csv (paired trials where
v2.1 had a clearly larger focus error, stigmator error or lower optical quality). For each
case the sandbox images, at 1024 x 768 and 2 us with one exposure per specimen (autoCB at
the reference focus), the start settings, the provider end settings, the v2.1 end settings
and the autoFocus/autoStig reference. No controller is re-run: the optics are set directly.
Writes report/alignment/sandbox/screenshots/<case>.png and index.md, and the control schema
(reduced-area controls) to outputs/sandbox/probe/schema.json. Read-only use of SandboxClient.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter, sobel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

DATA = ROOT / "report" / "alignment" / "sandbox" / "data"
OUT = ROOT / "report" / "alignment" / "sandbox" / "screenshots"
RUNS = {"v21b_10k_far": 10000, "v21b_10k_near": 10000, "v21_2k_far": 2000}
CAPTURE = {"res": "1024x768", "dwell": 2e-6}
TEXT, TEXT2 = "#191919", "#666666"


def num(v: str) -> float:
    try:
        return float(v)
    except ValueError:
        return float("nan")


def pick_cases(per_group: int = 3) -> list[dict]:
    cases = []
    for run, mag in RUNS.items():
        rows = list(csv.DictReader((DATA / run / "trials.csv").open(encoding="utf-8")))
        key = {(r["specimen"], r["trial"], r["method"]): r for r in rows}
        groups: dict[str, list] = {}
        for (spec, trial, method), v in key.items():
            p = key.get((spec, trial, "provider"))
            if method != "v21" or p is None:
                continue
            fv, fp = abs(num(v["focus_err_um"])), abs(num(p["focus_err_um"]))
            sv, sp = num(v["stig_err"]), num(p["stig_err"])
            qv, qp = num(v["optical_quality"]), num(p["optical_quality"])
            why = []
            if fv > 20 and fv > fp + 10:
                why.append(f"focus {fv:.0f} vs {fp:.0f} um")
            if sv > sp + 0.03:
                why.append(f"stig {sv:.3f} vs {sp:.3f}")
            if np.isfinite(qv) and np.isfinite(qp) and qv < qp - 0.03:
                why.append(f"OQ {qv:.2f} vs {qp:.2f}")
            if why:
                sev = max((fv - fp) / 50, (sv - sp) / 0.05, (qp - qv) / 0.05 if np.isfinite(qv + qp) else 0)
                groups.setdefault(spec, []).append(dict(run=run, mag=mag, specimen=spec, trial=int(trial),
                                                        why="; ".join(why), severity=sev, v21=v, provider=p))
        for g in groups.values():
            cases += sorted(g, key=lambda c: -c["severity"])[:per_group]
    return cases


def stretch(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi - lo < 1.0:  # a uniform (e.g. fully saturated) reference: show levels as they are
        return np.clip(img.astype(float) / 65535.0, 0, 1)
    return np.clip((img.astype(float) - lo) / (hi - lo), 0, 1)


def crop_box(ref: np.ndarray, h: int = 192, w: int = 256) -> tuple[int, int]:
    """Top-left corner of the h x w window with the most edge energy in the reference image."""
    a = gaussian_filter(ref.astype(float), 1.5)
    e = gaussian_filter(sobel(a, 0) ** 2 + sobel(a, 1) ** 2, (h / 4, w / 4))
    cy, cx = np.unravel_index(int(np.argmax(e)), e.shape) if e.max() > 0 else (a.shape[0] // 2, a.shape[1] // 2)
    return (int(np.clip(cy - h // 2, 0, a.shape[0] - h)), int(np.clip(cx - w // 2, 0, a.shape[1] - w)))


def spectrum(img: np.ndarray) -> np.ndarray:
    a = img.astype(float) - img.mean()
    a *= np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
    p = np.log10(np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2 + 1e-9)
    return np.clip((p - np.percentile(p, 50)) / (np.percentile(p, 99.9) - np.percentile(p, 50)), 0, 1)


def panel(case: dict, shots: dict, path: Path) -> None:
    ref = shots["reference"]["img"]
    lo, hi = np.percentile(ref, [0.5, 99.5])
    y0, x0 = crop_box(ref)
    cols = ["start", "provider", "v21", "reference"]
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.6), gridspec_kw={"height_ratios": [3, 1.9, 1.9]})
    for j, name in enumerate(cols):
        s = shots[name]
        img = stretch(s["img"], lo, hi)
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        axes[0, j].add_patch(plt.Rectangle((x0, y0), 256, 192, fill=False, ec="#ec4647", lw=1))
        axes[1, j].imshow(img[y0:y0 + 192, x0:x0 + 256], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[2, j].imshow(spectrum(s["img"][y0:y0 + 192, x0:x0 + 256]), cmap="magma", vmin=0, vmax=1)
        axes[0, j].set_title(s["title"], loc="left", fontsize=9, color=TEXT)
        for i in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    axes[1, 0].set_ylabel("2x crop (red box)", fontsize=9, color=TEXT2)
    axes[2, 0].set_ylabel("log power spectrum of crop", fontsize=9, color=TEXT2)
    fig.suptitle(f"{case['specimen']}, {case['mag']:,}x, {case['run']} trial {case['trial']}: v2.1 worse on "
                 f"{case['why']}  (1024 x 768, 2 us, same exposure and grey scale in all panels)",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def title(label: str, row: dict | None, ref: dict, optics: dict) -> str:
    df = (optics["focus"] - ref["focus"]) * 1e6
    ds = float(np.hypot(optics["stigX"] - ref["stigX"], optics["stigY"] - ref["stigY"]))
    t = f"{label}\nfocus {df:+.1f} um, stig err {ds:.3f}"
    if row is not None:
        t += f"\nOQ {num(row['optical_quality']):.2f}, {row['status']}, {row['frames']} frames"
    return t


def main() -> None:
    cases = pick_cases()
    print(f"{len(cases)} cases:", [(c["run"], c["specimen"], c["trial"]) for c in cases], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "sandbox" / "probe").mkdir(parents=True, exist_ok=True)
    index = ["# Sandbox cases where v2.1 did worse than the provider", "",
             "Generated by `scripts/sandbox_screenshots.py`. Columns: start, provider end, v2.1 end, "
             "autoFocus/autoStig reference. Rows: full frame, 2x crop of the most structured region "
             "(red box), log power spectrum of the crop (astigmatism shows as an elongated spectrum). "
             "Errors are relative to the reference; OQ is the validation run's optical quality.", ""]
    by_spec: dict[tuple, list] = {}
    for c in cases:
        c["png"] = f"{c['specimen']}_{c['mag']}x_{c['run']}_t{c['trial']}.png"
        index += [f"## {c['specimen']}, {c['mag']:,}x, {c['run']} trial {c['trial']}", "",
                  f"v2.1 worse on: {c['why']}.", "", f"![{c['png']}]({c['png']})", ""]
        if (OUT / c["png"]).is_file():  # already imaged
            continue
        by_spec.setdefault((c["specimen"], c["mag"]), []).append(c)
    with SandboxClient() as client:
        for wait_round in range(41):
            if not client.sandbox_sessions():
                break
            if wait_round == 40:
                sys.exit("A sandbox session stayed open for 20 min; not touching it.")
            print("sandbox slot in use; waiting 30 s", flush=True)
            time.sleep(30)
        schema_saved = False
        for (spec, mag), group in by_spec.items():
            s = client.session(spec, 11)
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            try:
                if not schema_saved:
                    (ROOT / "outputs" / "sandbox" / "probe" / "schema.json").write_text(
                        json.dumps(s.schema(), indent=1, default=str), encoding="utf-8")
                    schema_saved = True
                ref = {k: float(group[0]["v21"][f"ref_{k}"]) for k in ("focus", "stigX", "stigY")}
                live.set(mag=mag, fastMove=False, detector="etd", **CAPTURE, **ref)
                live.acquire()
                run_auto(live, "autoCB")
                cb = {k: float(live.get()[k]) for k in ("brightness", "contrast")}
                for c in group:
                    rows = {"start": None, "provider": c["provider"], "v21": c["v21"], "reference": None}
                    shots = {}
                    for name, row in rows.items():
                        if name == "reference":
                            optics = ref
                        elif name == "start":
                            optics = {k: float(c["v21"][f"start_{k}"]) for k in ("focus", "stigX", "stigY")}
                        else:
                            optics = {k: float(row[f"end_{k}"]) for k in ("focus", "stigX", "stigY")}
                        live.set(**optics, **cb)
                        img, _ = live.acquire()
                        label = {"start": "Start", "provider": "Provider baseline", "v21": "v2.1",
                                 "reference": "Reference (autoFocus, autoStig)"}[name]
                        shots[name] = {"img": np.asarray(img), "title": title(label, row, ref, optics)}
                    panel(c, shots, OUT / c["png"])
                    print("wrote", c["png"], flush=True)
            finally:
                s.close()
    (OUT / "index.md").write_text("\n".join(index), encoding="utf-8")
    print("done", time.strftime("%H:%M"))


if __name__ == "__main__":
    main()
