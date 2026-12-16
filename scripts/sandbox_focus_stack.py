"""Collect a live focus / stigmator / exposure image stack in the sandbox (read-only use of
SandboxClient; no challenge endpoints) for offline calibration of focus metrics.

    PYTHONPATH=src python scripts/sandbox_focus_stack.py --specimens cpu mems --tag stack1

Per specimen: reference by autoCB, autoFocus, autoStig, autoFocus at 10,000x; then, at the
fast-scan settings used by the controllers (256 x 192, 3 us):
  * 10,000x: focus offsets -1.6..+1.6 mm (dense near focus), repeats at 0 and +400 um,
    stigmator offsets per axis at focus, exposure grid at 0 and +400 um;
  * 2,000x: the same focus offsets, repeats, and the exposure grid at focus.
Writes outputs/sandbox/stack/<tag>/<specimen>.npz (frames, float32 native resolution) and
<specimen>.json (per-frame settings and read-outs).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import OPTICS, optics, run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OFFS_UM = [0, 10, -10, 20, -20, 40, -40, 70, -70, 110, -110, 170, -170, 260, -260, 400, -400,
           650, -650, 1000, -1000, 1600, -1600]
STIG = [0.07, -0.07, 0.15, -0.15, 0.3, -0.3, 0.5, -0.5]
EXPO = [(dc, db) for dc in (-15.0, 0.0, 15.0) for db in (-12.0, 0.0, 12.0)]
FAST = {"res": "256x192", "dwell": 3e-6}


def open_session(client: SandboxClient, name: str, seed: int):
    for wait_round in range(40):
        try:
            return client.session(name, seed)
        except Exception as exc:
            if getattr(exc, "status", None) != 429 or wait_round == 39:
                raise
            print(f"[{name}] sandbox slot busy (429); retrying in 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError("unreachable")


def collect(live: LiveAlignmentSession, ref: dict, frames: list, meta: list) -> None:
    def shot(kind: str, mag: float, df_um: float = 0.0, dsx: float = 0.0, dsy: float = 0.0,
             dc: float = 0.0, db: float = 0.0) -> None:
        live.set(mag=mag, focus=ref["focus"] + df_um * 1e-6,
                 stigX=float(np.clip(ref["stigX"] + dsx, -1, 1)), stigY=float(np.clip(ref["stigY"] + dsy, -1, 1)),
                 contrast=float(np.clip(ref["contrast"] + dc, 0, 100)),
                 brightness=float(np.clip(ref["brightness"] + db, -50, 50)))
        img, rd = live.acquire()
        frames.append(np.asarray(img, np.float32))
        meta.append({"kind": kind, "mag": mag, "df_um": df_um, "dsx": dsx, "dsy": dsy, "dc": dc, "db": db,
                     **{k: rd.get(k) for k in (*OPTICS, "mag", "t", "frameTime", "charging")}})

    for mag in (10000.0, 2000.0):
        for d in OFFS_UM:
            shot("focus", mag, d)
        for d in (0.0, 0.0, 0.0, 400.0, 400.0, 400.0):
            shot("repeat", mag, d)
        if mag == 10000.0:
            for v in STIG:
                shot("stig", mag, dsx=v)
            for v in STIG:
                shot("stig", mag, dsy=v)
        for d in ((0.0, 400.0) if mag == 10000.0 else (0.0,)):
            for dc, db in EXPO:
                shot("exposure", mag, d, dc=dc, db=db)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specimens", nargs="+", default=["cpu", "mems"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tag", default=time.strftime("stack_%Y%m%d_%H%M"))
    args = ap.parse_args()
    out = ROOT / "outputs" / "sandbox" / "stack" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with SandboxClient() as client:
        for wait_round in range(41):  # never touch another client's sandbox session
            if not client.sandbox_sessions():
                break
            if wait_round == 40:
                sys.exit("A sandbox session stayed open for 20 min; not touching it.")
            print("sandbox slot in use by another client; waiting 30 s", flush=True)
            time.sleep(30)
        for name in args.specimens:
            s = open_session(client, name, args.seed)
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            try:
                t0 = time.time()
                live.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
                live.acquire()
                autos = [run_auto(live, a) for a in ("autoCB", "autoFocus", "autoStig", "autoFocus")]
                ref = optics(live)
                live.set(**FAST)
                frames: list = []
                meta: list = []
                collect(live, ref, frames, meta)
                rd = s.readouts()
                np.savez_compressed(out / f"{name}.npz", frames=np.stack(frames))
                (out / f"{name}.json").write_text(json.dumps(
                    {"specimen": name, "seed": args.seed, "reference": ref, "autos": autos, "fast": FAST,
                     "stage": rd.get("stage"), "hfw": rd.get("hfw"), "frames": meta,
                     "wall_s": time.time() - t0}, indent=0, default=str), encoding="utf-8")
                print(f"[{name}] {len(frames)} frames in {time.time() - t0:.0f} s; ref {ref}", flush=True)
            finally:
                s.close()
    print("Stack in", out)


if __name__ == "__main__":
    main()
