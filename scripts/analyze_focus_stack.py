"""Offline comparison of focus metrics on a live sandbox stack (scripts/sandbox_focus_stack.py).

    PYTHONPATH=src python scripts/analyze_focus_stack.py outputs/sandbox/stack/stack1

Per specimen, magnification and metric: peak-to-floor ratio, arg-max error, repeat noise,
curve width, the range over which the curve stands above its floor, and exposure / stig
sensitivity. Prints a markdown table and writes metrics.csv next to the stack.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from sem_defect_hunt.coarse_to_fine_alignment import edge_score  # noqa: E402
from sem_defect_hunt.image_control import quality  # noqa: E402
from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402


def band_ratio(image: np.ndarray, band: tuple[float, float] = (0.06, 0.20),
               noise_band: tuple[float, float] = (0.35, 0.50)) -> float:
    """Diagnostic only (not used by a controller): mean spectral power in `band` over that in `noise_band` (radial, cycles per pixel).

    White detector noise has a flat spectrum, so a featureless or fully defocused frame
    scores about 1 whatever the exposure gain; specimen structure raises the ratio.
    """
    a = np.asarray(image, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    h, w = a.shape
    a = (a - a.mean()) * (np.hanning(h)[:, None] * np.hanning(w)[None, :])
    p = np.abs(np.fft.rfft2(a)) ** 2
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    sig = p[(r >= band[0]) & (r < band[1])].mean()
    noise = p[(r >= noise_band[0]) & (r <= noise_band[1])].mean()
    return float(sig / max(noise, 1e-30))


def edge_norm(img: np.ndarray) -> float:
    """Edge score after stretching p1..p99 to the full 16-bit range (removes the contrast gain)."""
    a = img.astype(np.float64)
    lo, hi = np.percentile(a, [1, 99])
    b = np.clip((a - lo) / max(hi - lo, 1.0), 0, 1) * 65535
    return edge_score(b.astype(np.uint16))[0]


METRICS = {
    "edge": lambda im: edge_score(im)[0],
    "edge_norm": edge_norm,
    "provider": sharpness_objective,
    "tenengrad": lambda im: quality(im).tenengrad,
    "band_mid": lambda im: band_ratio(im, (0.06, 0.20)),
    "band_low": lambda im: band_ratio(im, (0.02, 0.06)),
}
FAR_UM = {10000.0: 650.0, 2000.0: 1000.0}


def analyse(stack: Path) -> list[dict]:
    rows = []
    for jf in sorted(stack.glob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        frames = np.load(jf.with_suffix(".npz"))["frames"].round().astype(np.uint16)
        fm = meta["frames"]
        vals = {m: np.array([f(im) for im in frames]) for m, f in METRICS.items()}
        for mag in (10000.0, 2000.0):
            idx = lambda kind, **kw: [i for i, r in enumerate(fm) if r["kind"] == kind and r["mag"] == mag  # noqa: E731
                                      and all(abs(r[k] - v) < 1e-9 for k, v in kw.items())]
            foc = sorted(idx("focus"), key=lambda i: fm[i]["df_um"])
            x = np.array([fm[i]["df_um"] for i in foc])
            for m, v in vals.items():
                y = v[foc]
                far = np.abs(x) >= FAR_UM[mag]
                floor, floor_sd = float(np.median(y[far])), float(np.std(y[far]))
                peak = float(y[x == 0][0])
                rep0 = v[idx("repeat", df_um=0.0) + [foc[int(np.argmin(np.abs(x)))]]]
                rep4 = v[idx("repeat", df_um=400.0)]
                half = floor + 0.5 * (peak - floor)
                above = x[y >= half]
                visible = x[y > floor + max(3 * floor_sd, 0.05 * abs(floor))]
                row = {"specimen": meta["specimen"], "mag": int(mag), "metric": m,
                       "peak_over_floor": peak / floor if floor > 0 else float("nan"),
                       "argmax_um": float(x[int(np.argmax(y))]),
                       "cv_at_focus": float(np.std(rep0) / np.mean(rep0)) if np.mean(rep0) else float("nan"),
                       "cv_at_400": float(np.std(rep4) / np.mean(rep4)) if len(rep4) and np.mean(rep4) else float("nan"),
                       "fwhm_um": float(above.max() - above.min()) if len(above) else float("nan"),
                       "visible_um": float(np.abs(visible).max()) if len(visible) else 0.0}
                ex0 = v[idx("exposure", df_um=0.0)]
                ex4 = v[idx("exposure", df_um=400.0)]
                row["expo_spread_at_focus"] = float(ex0.max() / ex0.min()) if len(ex0) and ex0.min() > 0 else float("nan")
                row["expo_safe_400"] = (bool(ex0.min() > ex4.max()) if len(ex4) else "")
                if mag == 10000.0:
                    for ax in ("dsx", "dsy"):
                        s = v[idx("stig", **{ax: 0.3})] if idx("stig", **{ax: 0.3}) else []
                        sm = v[idx("stig", **{ax: -0.3})] if idx("stig", **{ax: -0.3}) else []
                        row[f"{ax}_0.3_rel"] = float(np.mean([*s, *sm]) / peak) if len(s) and peak else float("nan")
                rows.append(row)
    return rows


def main() -> None:
    stack = Path(sys.argv[1])
    rows = analyse(stack)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (stack / "metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)  # noqa: E731
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(k, "")) for k in keys) + " |")


if __name__ == "__main__":
    main()
