"""Sandbox specimen atlas: what every specimen looks like and what makes it hard to align.

    PYTHONPATH=src python scripts/sandbox_specimen_atlas.py [--coated] [specimen ...]

With --coated, every specimen is Au-coated first (vent, coat, pump, beam on), only 2000x and
10,000x are imaged, and results go to outputs/sandbox/atlas_coated/ (does coating make the
specimen alignable?).

For each specimen (seed 11, fresh sandbox session, stage centre):

1. 100x, 2000x and 10,000x at 1024 x 768, 1 us after the simulator's own autoCB / autoFocus
   (plus autoStig at 10,000x). One frame each, with the read-outs (charging, saturation).
2. At 10,000x, fast scan (256 x 192, 3 us, re-exposed): a 9-point focus sweep around the
   autoFocus result and +/-0.3 stigmator probes on each axis, scored with the provider's
   sharpness objective. The sweep gives the focus contrast (peak / floor) and the image shift
   between -50 um and +50 um defocus (phase correlation), which is the symptom of a misaligned
   final lens / aperture.
3. If the specimen charges at 10,000x: vent -> Au coat -> pump -> beam on, then the 10,000x
   frame again (coating first, per the team's charging rule).

Read-only use of the sandbox through SandboxClient (its guard blocks challenge endpoints).
Resumable: a specimen with an existing JSON is skipped. Writes outputs/sandbox/atlas/.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import optics, run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "atlas"
SPECIMENS = ("mems", "cpu", "insect", "dielectric", "tpp", "pic", "optics", "resist", "soimems",
             "photonic", "asic", "metalens")
MAGS = (100, 2000, 10000)
SWEEP_UM = (-200, -100, -50, -25, 0, 25, 50, 100, 200)
STIG_PROBE = 0.3
SEED = 11


def stats(img: np.ndarray) -> dict:
    a = img.astype(float)
    return {"p1_p50_p99": [float(v) for v in np.percentile(a, [1, 50, 99])],
            "sat_hi": float(np.mean(a >= 65000)), "sat_lo": float(np.mean(a <= 300)),
            "provider": float(sharpness_objective(img))}


def shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Integer-pixel translation of b relative to a by phase correlation."""
    fa, fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    r = fa * np.conj(fb)
    r /= np.maximum(np.abs(r), 1e-12)
    c = np.abs(np.fft.ifft2(r))
    dy, dx = np.unravel_index(int(np.argmax(c)), c.shape)
    h, w = c.shape
    return float(dx - w if dx > w // 2 else dx), float(dy - h if dy > h // 2 else dy)


def autos(live: LiveAlignmentSession, names: tuple[str, ...]) -> None:
    for a in names:
        run_auto(live, a)


def coat(s, live: LiveAlignmentSession, material: str = "au") -> dict:
    def until(cond, limit_s=120.0) -> float:
        t0 = float(s.readouts()["t"])
        while True:
            w = s.wait(0.25)
            if cond(w["readouts"]) or float(w["readouts"]["t"]) - t0 > limit_s:
                return float(w["readouts"]["t"]) - t0
    t = {"vent_s": (s.act("vent"), until(lambda r: r.get("vacuum") == "vented"))[1]}
    s.set(coat=material)
    t["coat_s"] = until(lambda r: r.get("coat") == material, 30.0)
    t["pump_s"] = (s.act("pump"), until(lambda r: r.get("vacuum") == "vac"))[1]
    t["beam_s"] = (s.act("beamOn"), until(lambda r: bool(r.get("beam")), 30.0))[1]
    return t


def run_specimen(client: SandboxClient, spec: str, coated: bool = False) -> None:
    out_dir = OUT.parent / "atlas_coated" if coated else OUT
    mags = (2000, 10000) if coated else MAGS
    rec: dict = {"specimen": spec, "seed": SEED, "mags": {}, "coated_first": coated}
    imgs: dict[str, np.ndarray] = {}
    s = client.session(spec, SEED)
    live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
    try:
        rd0 = s.readouts()
        rec["stage"] = rd0.get("stage")
        live.set(res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
        if coated:
            rec["coat"] = coat(s, live)
        for mag in mags:
            live.set(mag=mag)
            live.acquire()
            autos(live, ("autoCB", "autoFocus", "autoStig", "autoFocus", "autoCB") if mag == 10000
                  else ("autoCB", "autoFocus", "autoCB"))
            img, rd = live.acquire()
            rec["mags"][str(mag)] = {"hfw_um": float(rd["hfw"]) * 1e6, "charging": rd.get("charging"),
                                     **optics(live), **stats(img)}
            imgs[f"m{mag}"] = img
            print(spec, mag, rec["mags"][str(mag)], flush=True)

        ref = optics(live)
        live.set(res="256x192", dwell=3e-6)
        live.acquire()
        autos(live, ("autoCB",))
        sweep = []
        for d in SWEEP_UM:
            live.set(focus=ref["focus"] + d * 1e-6)
            img, _ = live.acquire()
            sweep.append({"df_um": d, **stats(img)})
            imgs[f"f{d:+d}"] = img
        live.set(focus=ref["focus"])
        stig = []
        for ax in ("stigX", "stigY"):
            for sgn in (-1, 1):
                live.set(**{ax: ref[ax] + sgn * STIG_PROBE})
                img, _ = live.acquire()
                stig.append({"axis": ax, "delta": sgn * STIG_PROBE, **stats(img)})
            live.set(**{ax: ref[ax]})
        img0, rd0 = live.acquire()
        drift_frames = [(img0, float(rd0["t"]))]
        for _ in range(6):  # image drift at fixed settings (charging deflects the beam steadily)
            im, rdd = live.acquire()
            drift_frames.append((im, float(rdd["t"])))
        (a, ta), (b, tb) = drift_frames[0], drift_frames[-1]
        dx, dy = shift_px(a.astype(float), b.astype(float))
        rec["drift_nm_per_s"] = float(np.hypot(dx, dy) * rec["mags"]["10000"]["hfw_um"] * 1e3 / a.shape[1]
                                      / max(tb - ta, 1e-9))
        p = [r["provider"] for r in sweep]
        rec["sweep"] = sweep
        rec["stig"] = stig
        rec["stig_ref_frame"] = stats(img0)
        rec["focus_contrast"] = float(max(p) / max(min(p), 1e-12))
        rec["best_df_um"] = SWEEP_UM[int(np.argmax(p))]
        rec["stig_drop"] = float(1 - np.mean([r["provider"] for r in stig]) / max(rec["stig_ref_frame"]["provider"], 1e-12))
        rec["shift_px_pm50um"] = shift_px(imgs["f-50"].astype(float), imgs["f+50"].astype(float))

        if rec["mags"]["10000"]["charging"] and not coated:
            live.set(res="1024x768", dwell=1e-6)
            rec["coat"] = coat(s, live)
            live.set(mag=10000)
            live.acquire()
            autos(live, ("autoCB", "autoFocus", "autoCB"))
            img, rd = live.acquire()
            rec["coated_10000"] = {"charging": rd.get("charging"), **optics(live), **stats(img)}
            imgs["coated"] = img
            print(spec, "coated", rec["coated_10000"], flush=True)
    finally:
        s.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{spec}.npz", **imgs)
    (out_dir / f"{spec}.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


def main() -> None:
    args = sys.argv[1:]
    coated = "--coated" in args
    args = [a for a in args if a != "--coated"]
    out_dir = OUT.parent / "atlas_coated" if coated else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in (args or SPECIMENS) if not (out_dir / f"{s}.json").exists()]
    with SandboxClient() as client:
        for wait_round in range(41):
            if not client.sandbox_sessions():
                break
            if wait_round == 40:
                sys.exit("A sandbox session stayed open for 20 min; not touching it.")
            time.sleep(30)
        for spec in todo:
            for attempt in range(2):
                try:
                    t0 = time.time()
                    run_specimen(client, spec, coated)
                    print(f"done {spec} in {time.time() - t0:.0f} s", flush=True)
                    break
                except Exception:
                    traceback.print_exc()
                    time.sleep(5)


if __name__ == "__main__":
    main()
