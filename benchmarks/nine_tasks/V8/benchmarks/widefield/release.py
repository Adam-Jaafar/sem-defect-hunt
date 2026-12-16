"""Verify scanned fields, save lossless crops and construct a self-describing dataset."""

from pathlib import Path
import sys, hashlib, json, math, csv, zipfile, os, shutil
from collections import Counter
from PIL import Image
import numpy as np
from screen import read, measure
from viewer import TITLE, TASK


def csvout(p, data):
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export(folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    source = sorted(folder.glob("[0-9][0-9]_*/T??_???.json"))
    uidset = set()
    seeds = set()
    hashes = set()
    annotations = []
    rows = []
    tasks = []
    reviews = (
        json.loads((folder.parent / "decisions.json").read_text())
        if (folder.parent / "decisions.json").exists()
        else {}
    )
    for f in source:
        m, A = read(f)
        uid = m["uid"]
        t = m["task"]
        n = int(uid[-3:])
        g = m["metrics"]["truth"]
        q = m["metrics"]["defects"][0]
        s = m["scan"]["settings"]
        h, w = A.shape
        d = m["d"]
        x, y = m["center_px"]
        px = d / m["feature_px"]
        seed = m["seed"]
        assert m["sha256"] not in hashes and uid not in uidset and seed not in seeds
        assert (
            np.allclose(q["at"], m["at"])
            and abs((s["wd"] - s["focus"]) * 1e6 - 82 - m["at"][1]) < 1e-5
        )
        assert (
            s["dwell"] == 5e-6
            and abs(s["tilt"]) + abs(s["rot"]) < 1e-10
            and m["scan"]["bits"] == 16
        )
        assert (
            0 < x < w
            and 0 < y < h
            and m["metrics"]["beam"]
            and not m["metrics"]["alarms"]
        )
        assert all(q[z] for z in ("inView", "sharp", "big")), (uid, q)
        uidset.add(uid)
        seeds.add(seed)
        hashes.add(m["sha256"])
        split = "train" if n <= 23 else "validation" if n <= 28 else "test"
        bb, v, metric, passed = measure(m, A)
        l, u, r, b = bb
        decision = reviews.get(uid, "")
        if not passed and not decision:
            raise ValueError(("Review this image before release", uid, v, metric))
        if decision.startswith("reject"):
            raise ValueError("replace " + uid)
        target = (
            "diameter_um"
            if t == 2
            else "side_um"
            if t == 7
            else "taper_rad"
            if t == 9
            else "stage_xy_um"
        )
        value = d if t in [2, 7] else g["cone_angle"] if t == 9 else ""
        tx, ty = -m["at"][0], -m["at"][2]
        area = dest / f.parent.name
        area.mkdir(exist_ok=True)
        frame = area / "frames" / f.with_suffix(".png").name
        crop = area / "crops" / (uid + "_crop.png")
        raw = area / "metadata" / f.name
        for file in (frame, crop, raw):
            file.parent.mkdir(exist_ok=True)
        for orig, o in ((f, raw), (f.with_suffix(".png"), frame)):
            if o.exists():
                o.unlink()
            try:
                os.link(orig, o)
            except OSError:
                shutil.copyfile(orig, o)
        Image.fromarray(A[u:b, l:r]).save(crop, compress_level=1)
        with Image.open(crop) as ci:
            assert np.array_equal(np.asarray(ci), A[u:b, l:r])
        rel = lambda p: str(p.relative_to(dest))
        times = m["timing_s"]
        row = dict(
            uid=uid,
            task=t,
            label=TITLE[t],
            split=split,
            specimen=m["specimen"],
            seed=seed,
            contrast_pct=s["contrast"],
            brightness_pct=s["brightness"],
            white_clip_pct=100 * float(np.mean(A == 65535)),
            full_frame=rel(frame),
            crop=rel(crop),
            sidecar=rel(raw),
            center_x_px=round(x, 5),
            center_y_px=round(y, 5),
            crop_left=l,
            crop_top=u,
            crop_right=r,
            crop_bottom=b,
            crop_x_px=round(x - l, 5),
            crop_y_px=round(y - u, 5),
            target_quantity=target,
            target_value=value,
            target_stage_x_um=tx,
            target_stage_y_um=ty,
            scale_quantity=m["key"],
            scale_value_um=d,
            feature_px=m["feature_px"],
            angle_deg=round(math.degrees(g["cone_angle"]), 6) if t == 9 else "",
            scan_stage_x_um=round(s["stageX"] * 1e6, 6),
            scan_stage_y_um=round(s["stageY"] * 1e6, 6),
            mag_x=round(s["mag"], 3),
            nominal_hfw_um=round(s["hfw"] * 1e6, 7),
            effective_pixel_um=round(px, 10),
            focus_mm=round(s["focus"] * 1000, 9),
            dwell_us=s["dwell"] * 1e6,
            in_view=q["inView"],
            big=q["big"],
            sharp=q["sharp"],
            screen=passed,
            metric=metric,
            score=v,
            review=decision,
            setup_s=times["setup"],
            scan_read_s=times["scan_and_read"],
            encode_s=times["encoding"],
            total_s=times["total"],
            sha256_png=m["sha256"],
            sha256_crop=sha(crop),
        )
        rows.append(row)
        ann = dict(
            uid=uid,
            task=t,
            requested=TASK[t],
            source="Virtual SEM 1.15.0, offline engine",
            split=split,
            center=[x, y],
            crop_bounds=bb,
            center_in_crop=[x - l, y - u],
            target={
                "quantity": target,
                "value": value if target != "stage_xy_um" else [tx, ty],
            },
        )
        if t in (1, 2, 5, 8):
            ann["nominal_circle"] = {
                "radius_px": m["feature_px"] / 2,
                "kind": "projected sphere envelope",
            }
        if t == 3:
            ann["slot_width_px"] = m["feature_px"]
        if t == 4:
            ann["nominal_gap_wh_px"] = [g["m4_w"] * 1e6 / px, d / px]
        if t in (6, 7):
            ann["nominal_square_side_px"] = m["feature_px"]
        if t == 9:
            ann["array"] = {
                "pitch_um": g["lattice_period"] * 1e6,
                "nominal_diameter_um": d,
                "height_um": g["pillar_h"] * 1e6,
                "taper_deg": row["angle_deg"],
                "angle_provenance": "simulator parameter, not independently measured",
            }
        annotations.append(ann)
    for t in range(1, 10):
        rs = [r for r in rows if r["task"] == t]
        if not rs:
            continue
        csvout(dest / Path(rs[0]["full_frame"]).parent.parent / "labels.csv", rs)
        a = lambda key: np.asarray([r[key] for r in rs])
        C = Counter(a("split"))
        tasks.append(
            dict(
                task=t,
                name=TITLE[t],
                goal=TASK[t],
                n=len(rs),
                train=C["train"],
                validation=C["validation"],
                test=C["test"],
                hfw_min_um=min(a("nominal_hfw_um")),
                hfw_max_um=max(a("nominal_hfw_um")),
                mag_min=min(a("mag_x")),
                mag_max=max(a("mag_x")),
                median_setup_s=np.median(a("setup_s")),
                median_scan_read_s=np.median(a("scan_read_s")),
                median_encode_s=np.median(a("encode_s")),
                median_total_s=np.median(a("total_s")),
                sum_s=sum(a("total_s")),
                screen_pass=sum(a("screen")),
            )
        )
    csvout(dest / "manifest.csv", rows)
    csvout(dest / "tasks.csv", tasks)
    (dest / "annotations.json").write_text(
        json.dumps(annotations, indent=1, ensure_ascii=False)
    )
    print(
        len(rows),
        "unique seeds/frames, verified crop pixels, split",
        Counter(r["split"] for r in rows),
        flush=True,
    )
    return rows


def pack(src, tar, omit=()):
    files = sorted(
        q
        for q in src.rglob("*")
        if q.is_file() and q.name not in omit and "__pycache__" not in str(q)
    )
    with zipfile.ZipFile(tar, "w") as z:
        for p in files:
            z.write(
                p,
                tar.stem + "/" + str(p.relative_to(src)),
                compress_type=zipfile.ZIP_STORED
                if p.suffix.lower() in [".jpg", ".png", ".pdf"]
                else zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(tar) as z:
        assert z.testzip() is None
    print(tar, tar.stat().st_size, len(files), "files")


if __name__ == "__main__":
    rows = export(
        Path(sys.argv[1] if len(sys.argv) > 1 else "dataset"),
        Path(sys.argv[2] if len(sys.argv) > 2 else "release"),
    )
