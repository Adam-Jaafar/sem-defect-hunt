"""Acquire held-out, target-guided local diagnostics from the native microscope.

The hosted instrument is never opened. A native marker has an empty primitive
list and no geometry override. Only the built-in flaw name changes the specimen.
All labels and poses stay in the offline evaluation index. This module is not
imported from the search policy. Label x,y are pixel-edge coordinates.
"""

import argparse
import base64
import csv
import hashlib
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..v5.standalone import _CAPTURE, Standalone, _match

TASKS = [
    ("loose_particle", "soimems", "particle", "particle_d", 100),
    ("particle_diameter", "photonic", "particle", "particle_d", 68),
    ("cracked_pad", "soimems", "pad_crack", "crack_w", 90),
    ("open_track", "asic", "track_crack", "crack_w", 17),
    ("short_circuit", "asic", "track_short", "short_d", 24),
    ("missing_pillars", "metalens", "patch_etched", "patch_size", 115),
    ("unetched_film", "metalens", "patch_unetched", "patch_size", 115),
    ("electrode_gap", "soimems", "gap_particle", "gap_particle_d", 6.6),
    ("pillar_taper", "metalens", "cone", "pillar_diameter", 4.8),
]
_PREPARE = """a=>{
  const s = window.semApi;
  if (location.protocol !== "file:" || s.mode!=="engine") throw Error("Local engine only");
  function check(r){if(!r.ok)throw Error(JSON.stringify(r));}
  s.stream(false);
  const cfg={specimen:a.specimen, seed32:a.seed,flaws:[a.flaw],
             defects:[{id:'site',anchor:a.anchor,at:[0,0,0],size:1,skip:[],prims:[]}],
             start:{beam:true,sample:true,vacuum:'vac'}};
  check(s.configure(cfg));
  const p=s.metrics().truth;
  cfg.defects[0].size=a.task===4?p.m4_w*1e6:a.task===3?15:p[a.key]*1e6;
  check(s.configure(cfg));
  for(const name of ['clearHistory','autoSource','autoLens','autoStigCentre','autoStig'])
      check(s.act(name));
  return {at:s.metrics().defects[0].at,truth:p,wd:s.readouts().stage.wd};
}"""


def acquire(page, out, task, replicate, seen=(), *, confirm=False):
    task_name, specimen, flaw, key, fov = TASKS[task - 1]
    seed = 491111 + 151 * task + replicate
    rng = random.Random(seed)
    start = time.perf_counter()
    ref = page.evaluate(
        _PREPARE,
        {
            "specimen": specimen,
            "flaw": flaw,
            "task": task,
            "key": key,
            "seed": seed,
            "anchor": "test_lattice" if task == 9 else flaw,
        },
    )
    truth = ref["truth"]
    x, y, z = ref["at"]
    d = truth[key] * 1e6
    fov *= rng.uniform(0.94, 1.06)
    ox, oy = rng.choice([-1, 1]) * rng.uniform(0.09, 0.16), rng.uniform(-0.087, 0.087)
    pitch = None
    if task == 9:
        # Choose one native lattice cell nearest its center. The reference point
        # is the pillar footprint on the test-square surface. Focus at midheight.
        pitch = truth["lattice_period"] * 1e6
        delta = (math.floor(30 / pitch) + 0.5) * pitch - 30
        x, y, z = x + delta, 0.02, z + delta
        fov = min(5.6, max(3.1, pitch * 9))
        ox = oy = 0
    if task == 8:
        fov = min(fov, d * 30)
    for angle in [0, 15, 30, 45] if task == 9 else [0]:
        # The tilt pivot is 82 µm below the sample surface. Rotation about
        # X is negative. Project a fixed material point into each detector.
        rad = math.radians(angle)
        ca, sa = math.cos(rad), math.sin(rad)
        height = y + 82
        sx, sy = ox * fov - x, (oy * fov + height * sa) / ca - z
        focus_height = (height + (0.3 if task == 9 else 0)) * ca + (z + sy) * sa
        settings = {
            "stageX": sx * 1e-6,
            "stageY": sy * 1e-6,
            "tilt": rad,
            "rot": 0,
            "focus": ref["wd"] - focus_height * 1e-6,
            "mag": 127000 / fov,
            "detector": "etd",
            "dwell": 5e-6,
            "tvScan": True,
            "tvres": "1024x768",
            "fastMove": False,
            "hv": 5500 if confirm else 15000,
            "spot": 3,
            "contrast": 28 if confirm else 20,
            "brightness": -6 if confirm else -10,
        }
        data = page.evaluate(_CAPTURE, settings)
        _match(data["applied"], settings)
        c = data["chunk"]
        _match(c, {"width": 1024, "rows": 768, "col0": 0, "row0": 0, "bits": 16})
        st = c["settings"]
        _match(
            st,
            {
                k: v
                for k, v in settings.items()
                if k not in ("tvres", "fastMove", "tvScan")
            },
        )
        flags = page.evaluate("()=>semApi.metrics().defects[0]")
        plane = np.frombuffer(base64.b64decode(c["pixels"], validate=True), dtype="<u2")
        image = plane.reshape(768, 1024)
        scale = 1 + (st["wd"] - st["focus"]) / 0.04
        px = st["pixel"] * 1e6 * scale
        u, v = 512 + (x + sx) / px, 384 + ((z + sy) * ca - height * sa) / px
        visible = int(all(flags[k] for k in ("inView", "big", "sharp")))
        name = f"t{task:02d}_{replicate}_{angle:02d}.png"
        if name in seen:
            start = time.perf_counter()
            continue
        target = out / name
        if target.exists():
            raise FileExistsError(f"Unindexed output already exists: {target.name}")
        Image.fromarray(image).save(target, compress_level=2)
        row = {
            "file": name,
            "task": task,
            "task_name": task_name,
            "case": f"{task}_{replicate}",
            "seed": seed,
            "specimen": specimen,
            "flaw": flaw,
            "x_px": u,
            "y_px": v,
            "pixel_um": px,
            "stage_x_um": sx,
            "stage_y_um": sy,
            "hfw_um": px * 1024,
            "tilt_deg": angle,
            "focus_mm": st["focus"] * 1e3,
            "size_um": d,
            "value": truth["cone_angle"] if task == 9 else d if task in (2, 7) else "",
            "unit": "rad" if task == 9 else "um" if task in (2, 7) else "",
            "visible": visible,
            "site_x_um": x,
            "site_height_um": y,
            "site_z_um": z,
            "pitch_um": pitch or "",
            "pillar_h_um": 0.6 if task == 9 else "",
            "nominal_hfw_um": st["hfw"] * 1e6,
            "sharp": int(flags["sharp"]),
            "in_view": int(flags["inView"]),
            "big": int(flags["big"]),
            "white_pct": round(float(np.mean(image == 65535)) * 100, 4),
            "black_pct": round(float(np.mean(image == 0)) * 100, 4),
            "wall_s": time.perf_counter() - start,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
        if confirm:
            row.update(
                hv_v=st["hv"],
                contrast_pct=st["contrast"],
                brightness_pct=st["brightness"],
                dwell_us=st["dwell"] * 1e6,
                split="confirmation",
            )
        print(
            name,
            visible,
            round(d, 4),
            round(u),
            round(v),
            row["white_pct"],
            round(row["wall_s"], 2),
            flush=True,
        )
        yield row
        start = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--browser")
    p.add_argument("--replicates", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--confirm",
        action="store_true",
        help="Disjoint confirmation set at 5.5 kV, contrast 28, brightness -6",
    )
    mode.add_argument(
        "--development-taper",
        action="store_true",
        help="Use a disjoint pair of native taper development seeds",
    )
    args = p.parse_args()
    offset = 100 if args.development_taper else 2 if args.confirm else 0
    if args.replicates is None:
        args.replicates = 3 if args.confirm else 2
    max_reps = 50 if offset else 2
    if not 1 <= args.replicates <= max_reps:
        p.error(f"Use 1 to {max_reps} replicates for this partition")
    args.out.mkdir(parents=True, exist_ok=True)
    index = args.out / "index.csv"
    seen = set()
    if index.exists():
        with index.open() as f:
            for row in csv.DictReader(f):
                n = int(row["case"].split("_")[1])
                if (
                    not offset < n <= offset + max_reps
                    or (row.get("split") == "confirmation") != args.confirm
                ):
                    p.error(
                        "Use separate directories for development and held-out scans"
                    )
                fpath = args.out / row["file"]
                if (
                    fpath.parent != args.out
                    or not fpath.is_file()
                    or fpath.is_symlink()
                ):
                    p.error("Missing or invalid indexed scan")
                if hashlib.sha256(fpath.read_bytes()).hexdigest() != row["sha256"]:
                    p.error("An indexed scan failed integrity verification")
                seen.add(row["file"])
    with Standalone(args.folder, "mems", 410, executable_path=args.browser) as cam:
        for n in range(1 + offset, args.replicates + 1 + offset):
            for task in [9] if args.development_taper else range(1, 10):
                if f"t{task:02d}_{n}_{45 if task == 9 else 0:02d}.png" in seen:
                    continue
                for row in acquire(
                    cam._page, args.out, task, n, seen, confirm=args.confirm
                ):
                    with index.open("a", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        if not stream.tell():
                            writer.writeheader()
                        writer.writerow(row)


if __name__ == "__main__":
    main()
