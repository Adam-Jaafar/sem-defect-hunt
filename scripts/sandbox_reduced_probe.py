"""Sandbox probe: reduced-area scans and beam shift (read-only use of SandboxClient).

    PYTHONPATH=src python scripts/sandbox_reduced_probe.py

At the autoFocus/autoStig reference on cpu and mems (10,000x): image shape, frame time and
content of reduced-area frames for several rsize and res values; image shift caused by beam
shift bsX/bsY (phase correlation); whether a reduced frame shows the field centre. Writes
outputs/sandbox/probe/reduced/<specimen>_*.npy and reduced_probe.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import run_auto  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "probe" / "reduced"


def shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(dy, dx) such that b ~ a shifted by (dy, dx), by phase correlation."""
    fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    r = np.fft.ifft2(fb * np.conj(fa) / (np.abs(fb * np.conj(fa)) + 1e-9)).real
    dy, dx = np.unravel_index(int(np.argmax(r)), r.shape)
    h, w = r.shape
    return float(dy - h if dy > h // 2 else dy), float(dx - w if dx > w // 2 else dx)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        for spec in ("cpu", "mems"):
            s = client.session(spec, 11)
            rec: dict = {}
            try:
                s.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
                s.acquire()
                for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                    run_auto(type("L", (), {"_call": staticmethod(lambda f, *x: f(*x)), "session": s,
                                            "wait": staticmethod(lambda t: s.wait(t))})(), a)
                rd = s.readouts()
                rec["readouts"] = {k: rd.get(k) for k in ("hfw", "pixel", "frameTime", "stage")}

                def grab(tag: str, **controls) -> dict:
                    s.set(**controls)
                    ft = float(s.readouts()["frameTime"])
                    s.wait(2 * ft + 0.05)
                    img = np.asarray(s.image())
                    np.save(OUT / f"{spec}_{tag}.npy", img)
                    info = {"controls": controls, "frameTime": ft, "shape": list(img.shape),
                            "dtype": str(img.dtype), "median": float(np.median(img)),
                            "nonzero_rows": int(np.count_nonzero(img.max(axis=1))),
                            "nonzero_cols": int(np.count_nonzero(img.max(axis=0)))}
                    print(spec, tag, info, flush=True)
                    return info

                rec["full_1024"] = grab("full_1024", res="1024x768", dwell=2e-6, reduced=False)
                for rs in (10, 25, 60):
                    rec[f"reduced_{rs}_1024"] = grab(f"reduced_{rs}_1024", res="1024x768", reduced=True, rsize=rs)
                rec["reduced_25_256"] = grab("reduced_25_256", res="256x192", reduced=True, rsize=25)
                rec["full_256"] = grab("full_256", res="256x192", reduced=False)
                # Beam shift: image shift per metre of bsX / bsY at 1024 x 768.
                base = None
                for tag, ctl in (("bs0", {"bsX": 0.0, "bsY": 0.0}), ("bsx", {"bsX": 3e-6, "bsY": 0.0}),
                                 ("bsy", {"bsX": 0.0, "bsY": 3e-6})):
                    info = grab(tag, res="1024x768", reduced=False, **ctl)
                    img = np.load(OUT / f"{spec}_{tag}.npy").astype(float)
                    if base is None:
                        base = img
                    else:
                        info["shift_px_dy_dx"] = shift_px(base, img)
                    rec[tag] = info
                s.set(bsX=0.0, bsY=0.0, reduced=False)
            finally:
                s.close()
            log[spec] = rec
    (OUT / "reduced_probe.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print("done", time.strftime("%H:%M"))


if __name__ == "__main__":
    main()
