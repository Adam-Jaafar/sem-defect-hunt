"""Sandbox probes for the open questions in report/alignment/sandbox/README.md (sections 4 and 6).

    PYTHONPATH=src python scripts/sandbox_concerns_probe.py [experiment ...]

Experiments (each in a fresh sandbox session, seed 11, results in outputs/sandbox/concerns/<name>.json;
an experiment whose JSON exists is skipped):

  freshness  After a write to each kind of control, is the next frame (one frame time later) new, or
             a mix of old and new rows? Controls: focus, stigX, contrast, brightness, bsX, stageX, hv,
             spot, detector, mag, res. cpu, 10,000x, 256 x 192, 3 us.
  drift      Charging over time at fixed settings (sharpness, median, image shift, `charging`), then
             `clearHistory`. cpu at 10,000x and insect at 2000x.
  shift      Beam shift and stage move: image shift per micrometre (2 x 2 matrices), and whether the
             frame after a stage move is settled. cpu, 10,000x, 512 x 384.
  lens       Final-lens (objective aperture) alignment: image shift between -25 and +25 um defocus as
             a function of apX / apY, the zero-shift solution, and `autoLens` for comparison; effect on
             the best focus, stigmators and sharpness. cpu, 10,000x, 512 x 384.
  stig       Is the stigmator optimum a property of the column (same everywhere) or of the field?
             autoStig at several stage positions and magnifications, on cpu and mems. Also the
             simulated time each built-in auto procedure takes.
  linefocus  Focus sweeps at fixed stigmator offsets (cpu, mems): does the metric peak at an astigmatic
             line focus? Frames saved for offline metric tests (report/.../linefocus_analysis.py).
  drift2     Does a non-charging specimen (mems) drift, and does `home` stop the drift on cpu?
  lfa        Line-focus astigmatism calibration: blur orientation and line-focus positions for known
             stigmator errors (8 directions, 3 sizes), seeds 11 / 23, srot 0 / 0.5, cpu and dielectric.
  lowvac     Low vacuum (60 / 130 Pa) with etd / lvd / bse against high vacuum: drift, saturation and
             sharpness on uncoated insect and metalens (the remedy where coating is locked).
  signal     Dark specimens (tpp, asic, photonic, resist, optics), Au-coated: does another detector
             (inlens, bse) or a larger spot give a usable image at 500x and 10,000x?

Read-only use of the sandbox through SandboxClient (its guard blocks challenge endpoints).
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
from sem_defect_hunt.image_control import quality  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession, native_frame  # noqa: E402
from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "concerns"
SEED = 11


def score(img: np.ndarray) -> float:
    return float(sharpness_objective(img))


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Translation of b relative to a in pixels (x, y) and the peak-to-sidelobe ratio. Hann window."""
    a, b = a.astype(float), b.astype(float)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    r = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    c = np.fft.fftshift(np.abs(np.fft.ifft2(r / np.maximum(np.abs(r), 1e-12))))
    k = np.unravel_index(int(np.argmax(c)), c.shape)
    # sub-pixel by a parabola through the peak and its neighbours on each axis
    def sub(v_m, v_0, v_p):
        d = v_m - 2 * v_0 + v_p
        return 0.0 if d == 0 else 0.5 * (v_m - v_p) / d
    ky, kx = k
    dy = sub(c[ky - 1, kx], c[ky, kx], c[(ky + 1) % c.shape[0], kx]) if 0 < ky else 0.0
    dx = sub(c[ky, kx - 1], c[ky, kx], c[ky, (kx + 1) % c.shape[1]]) if 0 < kx else 0.0
    side = np.ones_like(c, bool)
    side[max(ky - 5, 0):ky + 6, max(kx - 5, 0):kx + 6] = False
    psr = float((c[k] - c[side].mean()) / max(c[side].std(), 1e-12))
    # sign: a positive value means the content of b sits further right / down than in a
    return -(kx - c.shape[1] // 2 + dx), -(ky - c.shape[0] // 2 + dy), psr


def stats(img: np.ndarray) -> dict:
    a = img.astype(float)
    return {"score": score(img), "median": float(np.median(a)), "sat_hi": float(np.mean(a >= 65000)),
            "sat_lo": float(np.mean(a <= 300))}


def open_live(client: SandboxClient, spec: str, seed: int = SEED, **setup) -> tuple:
    for wait_round in range(40):
        try:
            s = client.session(spec, seed)
            break
        except Exception as exc:
            if getattr(exc, "status", None) != 429 or wait_round == 39:
                raise
            time.sleep(30)
    live = LiveAlignmentSession(s, settle_frames=1.0, margin_s=0.05)
    live.set(fastMove=False, detector="etd", **setup)
    live.acquire()
    return s, live


def reference(live: LiveAlignmentSession) -> dict:
    for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
        run_auto(live, a)
    return optics(live)


# --------------------------------------------------------------------------------------------
def exp_freshness(client: SandboxClient) -> dict:
    s, live = open_live(client, "cpu", mag=10000, res="1024x768", dwell=1e-6)
    out = {"setup": "cpu 10,000x, 256x192, 3 us; frames read after 1 and 2 frame times (+0.05 s)"}
    try:
        ref = reference(live)
        live.set(res="256x192", dwell=3e-6)
        live.acquire()
        run_auto(live, "autoCB")
        base = optics(live)
        out["reference"] = ref
        writes = [
            ("none", {}, {}),
            ("focus +50 um", {"focus": base["focus"] + 50e-6}, {"focus": base["focus"]}),
            ("stigX +0.2", {"stigX": base["stigX"] + 0.2}, {"stigX": base["stigX"]}),
            ("contrast +10", {"contrast": min(base["contrast"] + 10, 100)}, {"contrast": base["contrast"]}),
            ("brightness +8", {"brightness": min(base["brightness"] + 8, 50)}, {"brightness": base["brightness"]}),
            ("bsX +2 um", {"bsX": 2e-6}, {"bsX": 0.0}),
            ("stageX +2 um", {"stageX": 2e-6}, {"stageX": 0.0}),
            ("hv 15 -> 14 kV", {"hv": 14000}, {"hv": 15000}),
            ("spot 3 -> 4", {"spot": 4}, {"spot": 3}),
            ("detector etd -> inlens", {"detector": "inlens"}, {"detector": "etd"}),
            ("mag 10,000 -> 12,000", {"mag": 12000}, {"mag": 10000}),
            ("res 256x192 -> 512x384", {"res": "512x384"}, {"res": "256x192"}),
        ]
        rows = []
        for name, change, revert in writes:
            st = s.state()
            ft = float(st["readouts"]["frameTime"])
            s.wait(3 * ft)
            res0 = st["controls"]["res"]
            A = native_frame(s.image(), res0)
            t0 = float(s.readouts()["t"])
            if change:
                s.set(**change)
            ft1 = float(s.state()["readouts"]["frameTime"])
            res1 = s.get()["res"]
            w1 = s.wait(ft1 + 0.05)
            f1 = native_frame(s.image(), res1)
            w2 = s.wait(ft1)
            f2 = native_frame(s.image(), res1)
            w3 = s.wait(4 * ft1)
            B = native_frame(s.image(), res1)
            r = {"write": name, "frame_time_s": [ft, ft1], "t_after_write_s": [float(w1["readouts"]["t"]) - t0,
                                                                              float(w2["readouts"]["t"]) - t0],
                 "A": stats(A), "f1": stats(f1), "f2": stats(f2), "B": stats(B),
                 "hv_readout": [w1["readouts"].get("hv"), w2["readouts"].get("hv"), w3["readouts"].get("hv")]}
            if A.shape == B.shape:
                def old_rows(f):
                    dA = ((f.astype(float) - A) ** 2).mean(axis=1)
                    dB = ((f.astype(float) - B) ** 2).mean(axis=1)
                    differ = ((A.astype(float) - B) ** 2).mean(axis=1) > 2 * np.median(dB)
                    return float(np.mean((dA < dB) & differ)), float(np.mean(differ))
                r["old_rows_f1"], r["rows_that_differ"] = old_rows(f1)
                r["old_rows_f2"], _ = old_rows(f2)
            for k in ("f1", "f2"):
                r[f"{k}_score_vs_B"] = r[k]["score"] / max(r["B"]["score"], 1e-12) - 1
                r[f"{k}_median_vs_B"] = r[k]["median"] / max(r["B"]["median"], 1e-12) - 1
            rows.append(r)
            print("freshness", name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                                       if k.startswith(("f1_", "f2_", "old_", "rows_"))}, flush=True)
            if revert:
                s.set(**revert)
                s.wait(4 * float(s.state()["readouts"]["frameTime"]))
        out["writes"] = rows
    finally:
        s.close()
    return out


def exp_drift(client: SandboxClient) -> dict:
    out = {}
    for spec, mag, n_before, n_after in (("cpu", 10000, 30, 10), ("insect", 2000, 15, 8)):
        s, live = open_live(client, spec, mag=mag, res="1024x768", dwell=1e-6)
        try:
            first = live.acquire()[1]
            rec = {"charging_first_frame": first.get("charging")}
            reference(live)
            live.set(res="512x384", dwell=1e-6)
            live.acquire()
            run_auto(live, "autoCB")
            frames, f0 = [], None
            def snap(tag):
                nonlocal f0
                img, rd = live.acquire()
                if f0 is None:
                    f0 = img
                dx, dy, psr = phase_shift(f0, img)
                frames.append({"tag": tag, "t": float(rd["t"]), "charging": rd.get("charging"), **stats(img),
                               "shift_px": [dx, dy], "psr": psr,
                               "stage": rd.get("stage")})
            for _ in range(n_before):
                snap("before")
            live._call(s.act, "clearHistory")
            live.wait(0.3)
            for _ in range(n_after):
                snap("after clearHistory")
            rec["frames"] = frames
            out[f"{spec}_{mag}x"] = rec
            print("drift", spec, [(f["tag"][:6], round(f["t"], 1), round(f["score"] / frames[0]["score"], 3),
                                   [round(v, 1) for v in f["shift_px"]], f["charging"]) for f in frames[::3]],
                  flush=True)
        finally:
            s.close()
    return out


def exp_shift(client: SandboxClient) -> dict:
    s, live = open_live(client, "cpu", mag=10000, res="1024x768", dwell=1e-6)
    out = {}
    try:
        out["reference"] = reference(live)
        live.set(res="512x384", dwell=1e-6)
        live.acquire()
        run_auto(live, "autoCB")
        base, rd = live.acquire()
        out["pixel_nm"] = float(rd["pixel"]) * 1e9 * 1024 / 512
        moves = []
        for key, val in (("bsX", 1e-6), ("bsX", 3e-6), ("bsY", 1e-6), ("bsY", 3e-6), ("bsX", -3e-6),
                         ("stageX", 1e-6), ("stageX", 3e-6), ("stageY", 1e-6), ("stageY", 3e-6), ("stageX", -3e-6)):
            live.set(**{key: val})
            img1, rd1 = live.acquire()
            img2, _ = live.acquire()
            dx, dy, psr = phase_shift(base, img1)
            dx2, dy2, psr2 = phase_shift(base, img2)
            moves.append({"control": key, "value_um": val * 1e6, "shift_px": [dx, dy], "psr": psr,
                          "second_frame_shift_px": [dx2, dy2], "stage": rd1.get("stage")})
            print("shift", key, val * 1e6, [round(dx, 2), round(dy, 2)], round(psr, 1), [round(dx2, 2), round(dy2, 2)],
                  flush=True)
            live.set(**{key: 0.0})
            live.acquire()
        out["moves"] = moves
    finally:
        s.close()
    return out


def exp_lens(client: SandboxClient) -> dict:
    s, live = open_live(client, "cpu", mag=10000, res="1024x768", dwell=1e-6)
    out = {}
    try:
        ref = reference(live)
        out["reference_before"] = ref
        out["ap_start"] = {k: float(s.get()[k]) for k in ("apX", "apY")}
        live.set(res="512x384", dwell=1e-6)
        live.acquire()
        run_auto(live, "autoCB")

        def swing(ap: dict, d_um: float = 25.0) -> dict:
            live.set(**ap, focus=ref["focus"] - d_um * 1e-6)
            a, _ = live.acquire()
            live.set(focus=ref["focus"] + d_um * 1e-6)
            b, _ = live.acquire()
            live.set(focus=ref["focus"])
            c, _ = live.acquire()
            dx, dy, psr = phase_shift(a, b)
            return {"ap": ap, "shift_px": [dx, dy], "psr": psr, "score_at_ref_focus": score(c)}

        a0 = out["ap_start"]
        grid = [dict(a0)] + [{"apX": a0["apX"] + d, "apY": a0["apY"]} for d in (-0.2, 0.2)] + \
               [{"apX": a0["apX"], "apY": a0["apY"] + d} for d in (-0.2, 0.2)]
        pts = [swing(g) for g in grid]
        for p in pts:
            print("lens", p["ap"], [round(v, 2) for v in p["shift_px"]], round(p["psr"], 1), flush=True)
        out["grid"] = pts
        # linear model: shift = s0 + J @ (ap - a0)
        X = np.array([[p["ap"]["apX"] - a0["apX"], p["ap"]["apY"] - a0["apY"], 1.0] for p in pts])
        Y = np.array([p["shift_px"] for p in pts])
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        J, s0 = coef[:2].T, coef[2]
        d_ap = np.linalg.solve(J, -s0)
        out["jacobian_px_per_unit"] = J.tolist()
        out["s0_px"] = s0.tolist()
        sol = {"apX": float(np.clip(a0["apX"] + d_ap[0], -1, 1)), "apY": float(np.clip(a0["apY"] + d_ap[1], -1, 1))}
        out["solution"] = swing(sol)
        print("lens solution", sol, out["solution"]["shift_px"], flush=True)
        live.set(**a0)
        live.set(res="1024x768", dwell=1e-6)
        live.acquire()
        t0 = float(s.readouts()["t"])
        run_auto(live, "autoLens")
        out["autoLens_sim_s"] = float(s.readouts()["t"]) - t0
        auto_ap = {k: float(s.get()[k]) for k in ("apX", "apY")}
        out["autoLens_ap"] = auto_ap
        live.set(res="512x384", dwell=1e-6)
        live.acquire()
        out["autoLens_swing"] = swing(auto_ap)
        print("autoLens", auto_ap, out["autoLens_swing"]["shift_px"], flush=True)
        live.set(res="1024x768", dwell=1e-6)
        live.acquire()
        out["reference_after_autoLens"] = reference(live)
        # sharpness at the respective best focus, same exposure, before vs after lens alignment
        live.set(res="512x384", dwell=3e-6, brightness=ref["brightness"], contrast=ref["contrast"])
        after = out["reference_after_autoLens"]
        live.set(**auto_ap, focus=after["focus"], stigX=after["stigX"], stigY=after["stigY"])
        sa = [score(live.acquire()[0]) for _ in range(3)]
        live.set(**a0, focus=ref["focus"], stigX=ref["stigX"], stigY=ref["stigY"])
        sb = [score(live.acquire()[0]) for _ in range(3)]
        out["sharpness_best_aligned_vs_start"] = [float(np.mean(sa)), float(np.mean(sb))]
        print("lens sharpness aligned / start", out["sharpness_best_aligned_vs_start"], flush=True)
    finally:
        s.close()
    return out


def exp_stig(client: SandboxClient) -> dict:
    out = {"autos_sim_s": {}, "stig": []}
    for spec in ("cpu", "mems"):
        s, live = open_live(client, spec, mag=10000, res="1024x768", dwell=1e-6)
        try:
            for name in ("autoCB", "autoFocus", "autoStig", "autoLens", "autoStigCentre"):
                t0 = float(s.readouts()["t"])
                r = run_auto(live, name)
                out["autos_sim_s"].setdefault(name, []).append(float(s.readouts()["t"]) - t0)
            for mag, pos in ((10000, (0, 0)), (10000, (200e-6, 0)), (10000, (0, -200e-6)), (5000, (0, 0)),
                             (2000, (0, 0))):
                live.set(mag=mag, stageX=pos[0], stageY=pos[1], stigX=0.0, stigY=0.0)
                live.acquire()
                for a in ("autoCB", "autoFocus", "autoStig"):
                    run_auto(live, a)
                o = optics(live)
                out["stig"].append({"specimen": spec, "mag": mag, "stage_um": [pos[0] * 1e6, pos[1] * 1e6],
                                    "stigX": o["stigX"], "stigY": o["stigY"], "focus": o["focus"]})
                print("stig", spec, mag, pos, round(o["stigX"], 4), round(o["stigY"], 4), flush=True)
        finally:
            s.close()
    return out


def exp_linefocus(client: SandboxClient) -> dict:
    """Focus sweeps at fixed stigmator offsets: does the metric peak at a line focus instead of the
    circle of least confusion? Frames saved to linefocus_<specimen>.npz for offline metric tests."""
    out = {"stig_offsets": [(0.0, 0.0), (0.3, 0.0), (0.0, 0.3), (0.21, 0.21)],
           "focus_offsets_um": list(range(-150, 151, 15))}
    for spec in ("cpu", "mems"):
        s, live = open_live(client, spec, mag=10000, res="1024x768", dwell=1e-6)
        try:
            ref = reference(live)
            live.set(res="256x192", dwell=3e-6)
            live.acquire()
            run_auto(live, "autoCB")
            frames, meta = [], []
            for dsx, dsy in out["stig_offsets"]:
                for df in out["focus_offsets_um"]:
                    live.set(focus=ref["focus"] + df * 1e-6, stigX=ref["stigX"] + dsx, stigY=ref["stigY"] + dsy)
                    img, _ = live.acquire()
                    frames.append(img.astype(np.uint16))
                    meta.append({"dsx": dsx, "dsy": dsy, "df_um": df, "score": score(img)})
            np.savez_compressed(OUT / f"linefocus_{spec}.npz", frames=np.stack(frames))
            out[spec] = {"reference": ref, "frames": meta}
            print("linefocus", spec, "done", flush=True)
        finally:
            s.close()
    return out


def exp_drift2(client: SandboxClient) -> dict:
    """Does a non-charging specimen drift, and does `home` clear the drift on a charging one?"""
    out = {}
    for spec, action in (("mems", None), ("cpu", "home")):
        s, live = open_live(client, spec, mag=10000, res="1024x768", dwell=1e-6)
        try:
            reference(live)
            live.set(res="512x384", dwell=1e-6)
            live.acquire()
            run_auto(live, "autoCB")
            frames, f0 = [], None
            def snap(tag):
                nonlocal f0
                img, rd = live.acquire()
                f0 = img if f0 is None else f0
                dx, dy, psr = phase_shift(f0, img)
                frames.append({"tag": tag, "t": float(rd["t"]), "shift_px": [dx, dy], "psr": psr,
                               "stage": rd.get("stage"), **stats(img)})
            for _ in range(12):
                snap("before")
            if action:
                live._call(s.act, action)
                live.wait(1.0)
                f0 = None
                for _ in range(12):
                    snap(f"after {action}")
            out[spec] = frames
            print("drift2", spec, [(f["tag"][:6], round(f["t"], 1), [round(v, 1) for v in f["shift_px"]]) for f in frames[::3]],
                  flush=True)
        finally:
            s.close()
    return out


def orientation(img: np.ndarray) -> tuple[float, float]:
    """Dominant gradient direction (degrees, image axes, -90..90) and structure-tensor direction ratio
    (1 = isotropic). An astigmatic line focus blurs along one direction: low ratio, and the angle gives
    the direction of the sharp edges."""
    from scipy import ndimage as ndi
    a = ndi.gaussian_filter(img.astype(float) / 65535.0, 1.0)
    gx, gy = ndi.sobel(a, 1), ndi.sobel(a, 0)
    xx, yy, xy = (gx * gx).mean(), (gy * gy).mean(), (gx * gy).mean()
    gap = np.hypot(xx - yy, 2 * xy)
    return float(np.degrees(0.5 * np.arctan2(2 * xy, xx - yy))), float(max(xx + yy - gap, 0) / max(xx + yy + gap, 1e-16))


def exp_lfa(client: SandboxClient) -> dict:
    """Line-focus astigmatism (LFA) calibration: for stigmator errors of known size |A| and direction phi,
    frames around the two predicted line foci (reference focus -+ k |A|, k = 150 um per unit) and at the
    midpoint. Checks k, the mapping between phi and the blur orientation, and its dependence on the seed,
    the specimen and the scan rotation (srot). 256 x 192, 3 us (the v2.2 working scan), 10,000x."""
    k_um = 150.0
    configs = [(0.3, phi) for phi in range(0, 360, 45)] + [(0.15, 0), (0.45, 0), (0.2, 120)]
    out = {"k_model_um_per_unit": k_um, "configs": configs, "runs": []}
    for spec, seed, srot in (("cpu", 11, 0.0), ("cpu", 23, 0.0), ("cpu", 11, 0.5), ("dielectric", 11, 0.0)):
        s, live = open_live(client, spec, seed=seed, mag=10000, res="1024x768", dwell=1e-6)
        try:
            if srot:
                live.set(srot=srot)
                live.acquire()
            ref = reference(live)
            live.set(res="256x192", dwell=3e-6)
            live.acquire()
            run_auto(live, "autoCB")
            run = {"specimen": spec, "seed": seed, "srot": srot, "reference": ref, "frames": []}
            imgs = []
            for amp, phi in configs:
                dsx, dsy = amp * np.cos(np.radians(phi)), amp * np.sin(np.radians(phi))
                d = k_um * amp
                for df in (-d - 15, -d, -d + 15, 0.0, d - 15, d, d + 15):
                    live.set(focus=ref["focus"] + df * 1e-6, stigX=float(np.clip(ref["stigX"] + dsx, -1, 1)),
                             stigY=float(np.clip(ref["stigY"] + dsy, -1, 1)))
                    img, _ = live.acquire()
                    th, ratio = orientation(img)
                    imgs.append(img.astype(np.uint16))
                    run["frames"].append({"amp": amp, "phi": phi, "df_um": df, "theta": th, "ratio": ratio,
                                          "score": score(img)})
            np.savez_compressed(OUT / f"lfa_{spec}_s{seed}_r{srot}.npz", frames=np.stack(imgs))
            out["runs"].append(run)
            low = [f for f in run["frames"] if f["amp"] == 0.3 and abs(f["df_um"] + 45) < 1]
            print("lfa", spec, seed, srot, [(f["phi"], round(f["theta"]), round(f["ratio"], 2)) for f in low], flush=True)
        finally:
            s.close()
    return out


def exp_lowvac(client: SandboxClient) -> dict:
    """Low vacuum as the charging remedy where coating is locked (cone-angle): image statistics and
    charging drift for high / low vacuum and the etd, lvd and bse detectors, on uncoated insect
    (2000x, 10,000x) and metalens (10,000x, 30,000x). autoCB per condition (sandbox only) so that the
    exposure is comparable; 8 frames at 512 x 384, 1 us; drift = shift first -> last frame."""
    conds = [("high", "etd"), ("high", "bse"), ("low60", "etd"), ("low60", "lvd"), ("low60", "bse"), ("low130", "lvd")]
    out = {"conditions": conds, "runs": []}
    for spec, mags in (("insect", (2000, 10000)), ("metalens", (10000, 30000))):
        s, live = open_live(client, spec, mag=mags[0], res="1024x768", dwell=1e-6)
        try:
            ref = reference(live)
            for mag in mags:
                for vac, det in conds:
                    t0 = float(s.readouts()["t"])
                    if vac == "high":
                        live.set(lowVac=False, detector=det, mag=mag, res="512x384", dwell=1e-6)
                    else:
                        live.set(lowVac=True, pres=float(vac[3:]), detector=det, mag=mag, res="512x384", dwell=1e-6)
                    vac_log = []
                    for _ in range(40):  # wait for the chamber to settle (record the vacuum read-out)
                        w = live.wait(0.5)
                        vac_log.append((float(w["readouts"]["t"]) - t0, w["readouts"].get("vacuum"),
                                        w["readouts"].get("pressure", w["readouts"].get("pres"))))
                        if len(vac_log) > 2 and vac_log[-1][1:] == vac_log[-2][1:] == vac_log[-3][1:]:
                            break
                    live.set(focus=ref["focus"], stigX=ref["stigX"], stigY=ref["stigY"])
                    try:
                        run_auto(live, "autoCB")
                        cb_err = ""
                    except Exception as exc:
                        cb_err = f"{type(exc).__name__}: {exc}"
                    frames, f0 = [], None
                    for _ in range(8):
                        img, rd = live.acquire()
                        f0 = img if f0 is None else f0
                        dx, dy, psr = phase_shift(f0, img)
                        q = quality(img)
                        frames.append({"t": float(rd["t"]), "shift_px": [dx, dy], "psr": psr, "charging": rd.get("charging"),
                                       "texture_ratio": q.texture_ratio, "p01": q.p01, "p99": q.p99, **stats(img)})
                    dt = frames[-1]["t"] - frames[0]["t"]
                    pix_nm = 0.127 / mag / 512 * 1e9
                    drift = float(np.hypot(*frames[-1]["shift_px"])) * pix_nm / max(dt, 1e-9)
                    np.save(OUT / f"lowvac_{spec}_{mag}_{vac}_{det}.npy", img.astype(np.uint16))
                    rec = {"specimen": spec, "mag": mag, "vacuum": vac, "detector": det, "autoCB_error": cb_err,
                           "settle_s": vac_log[-1][0] if vac_log else None, "vacuum_log": vac_log[-3:],
                           "drift_nm_per_s": drift, "frames": frames}
                    out["runs"].append(rec)
                    print("lowvac", spec, mag, vac, det, "drift", round(drift), "nm/s white",
                          round(frames[-1]["sat_hi"], 3), "black", round(frames[-1]["sat_lo"], 3),
                          "score", round(frames[-1]["score"], 5), "texture", round(frames[-1]["texture_ratio"], 1),
                          "charging", frames[-1]["charging"], cb_err[:60], flush=True)
            live.set(lowVac=False, detector="etd")
        finally:
            s.close()
    return out


def _coat(live: LiveAlignmentSession) -> dict:
    from sem_defect_hunt.specimen_prep import coat
    return coat(live)


def _signal_conditions(live: LiveAlignmentSession, spec: str, coat: str, conds: list[tuple], out: dict) -> None:
    """One frame per (mag, hv, detector, spot) after autoCB (and autoFocus at 10,000x); 512 x 384, 1 us."""
    from sem_defect_hunt.provider_baseline import sharpness_objective
    from sem_defect_hunt.specimen_prep import block_structure
    for mag, hv, det, spot in conds:
        live.set(hv=hv, detector=det, spot=spot, mag=mag, res="512x384", dwell=1e-6)
        live.acquire()
        errs = []
        for a in (("autoCB", "autoFocus", "autoCB") if mag >= 10000 else ("autoCB",)):
            try:
                run_auto(live, a)
            except Exception as exc:
                errs.append(f"{a}: {type(exc).__name__}: {exc}"[:120])
        img, rd = live.acquire()
        q = quality(img)
        e, r = block_structure(img)
        k = np.unravel_index(int(np.argmax(e)), e.shape)
        rec = {"specimen": spec, "coat": coat, "mag": mag, "hv": hv, "detector": det, "spot": spot, "errors": errs,
               "charging": rd.get("charging"), "landing": rd.get("landing"), "probe_current": rd.get("probeCurrent"),
               **optics(live), **stats(img), "p01": q.p01, "p99": q.p99, "texture_ratio": q.texture_ratio,
               "direction_ratio": q.direction_ratio, "sharpness": float(sharpness_objective(img)),
               "best_block_energy": float(e[k]), "best_block_ratio": float(r[k]),
               "median_block_energy": float(np.median(e)), "best_block": [int(k[0]), int(k[1])]}
        out["runs"].append(rec)
        np.save(OUT / f"signal_{spec}_{coat}_{mag}_{hv // 1000}kV_{det}_s{spot}.npy", img.astype(np.uint16))
        print("signal", spec, coat, mag, f"{hv // 1000}kV", det, spot, "B/C", round(rec["brightness"]),
              round(rec["contrast"]), "med", round(rec["median"]), "white", round(rec["sat_hi"], 3), "black",
              round(rec["sat_lo"], 3), "texture", round(q.texture_ratio, 1), "block", round(float(e[k]), 1),
              "charging", rec["charging"], errs[:1], flush=True)


def exp_signal(client: SandboxClient) -> dict:
    """Signal after coating: detector, spot, beam energy and coating material.

    Dark specimens (tpp, asic, photonic, resist): autoCB at brightness 50 / contrast 100 and still 65-68 %
    black after an Au coat at 10,000x; the SOI photonic IC lost structure with the coat (focus peak / floor
    6.7 uncoated, 2.8 coated). Does a detector, a larger spot, a higher beam energy (deeper interaction,
    through the coating) or another coating (Pt 5 nm, carbon 20 nm instead of Au 10 nm) bring it back?
    And does a coat weaken the structure of a specimen that does not charge (mems)?
      A. Au-coated tpp, asic, photonic, resist: 10,000x at 10 / 15 / 20 / 30 kV x etd / inlens / bse
         (spot 3); spot 6 and 9 at 15 kV; 500x at 15 kV.
      B. photonic and tpp uncoated, Pt- and C-coated: 10,000x at 15 / 30 kV x etd / bse.
      C. mems (no charging) uncoated, Au- and C-coated: 10,000x at 15 / 30 kV x etd / bse.
    One fresh session per specimen and coating; per condition autoCB (sandbox only), at 10,000x also
    autoFocus; 512 x 384, 1 us."""
    from sem_defect_hunt.specimen_prep import coat as do_coat
    dets = ("etd", "inlens", "bse")
    cond_a = ([(10000, hv, d, 3) for hv in (10000, 15000, 20000, 30000) for d in dets]
              + [(10000, 15000, d, sp) for sp in (6, 9) for d in dets] + [(500, 15000, d, 3) for d in dets])
    cond_bc = [(10000, hv, d, 3) for hv in (15000, 30000) for d in ("etd", "bse")]
    plan = ([(spec, "au", cond_a) for spec in ("tpp", "asic", "photonic", "resist")]
            + [(spec, c, cond_bc) for spec in ("photonic", "tpp") for c in ("none", "pt", "c")]
            + [("mems", c, cond_bc) for c in ("none", "au", "c")])
    out = {"plan": [(sp, c, len(cd)) for sp, c, cd in plan], "runs": [], "coat": {}}
    for spec, material, conds in plan:
        s, live = open_live(client, spec, mag=500, res="1024x768", dwell=1e-6)
        try:
            if material != "none":
                out["coat"][f"{spec}_{material}"] = do_coat(live, material)
            _signal_conditions(live, spec, material, conds, out)
        except Exception as exc:  # record and go on with the next specimen
            out.setdefault("errors", []).append(f"{spec} {material}: {type(exc).__name__}: {exc}"[:200])
            traceback.print_exc()
        finally:
            s.close()
    return out


EXPERIMENTS = {"freshness": exp_freshness, "drift": exp_drift, "shift": exp_shift, "lens": exp_lens,
               "stig": exp_stig, "linefocus": exp_linefocus, "drift2": exp_drift2, "lfa": exp_lfa, "lowvac": exp_lowvac,
               "signal": exp_signal}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(EXPERIMENTS)
    with SandboxClient() as client:
        for wait_round in range(41):
            if not client.sandbox_sessions():
                break
            if wait_round == 40:
                sys.exit("A sandbox session stayed open for 20 min; not touching it.")
            time.sleep(30)
        for name in names:
            path = OUT / f"{name}.json"
            if path.exists():
                print("skip", name)
                continue
            try:
                t0 = time.time()
                res = EXPERIMENTS[name](client)
                path.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
                print(f"done {name} in {time.time() - t0:.0f} s", flush=True)
            except Exception:
                traceback.print_exc()


if __name__ == "__main__":
    main()
