"""Check image pixels around the Virtual SEM label. Flag weak evidence for visual review."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np, json, csv, sys, hashlib, math
from scipy import ndimage as ndi
from collections import defaultdict


def read(f):
    m = json.loads(f.read_text())
    img = f.with_suffix(".png")
    assert hashlib.sha256(img.read_bytes()).hexdigest() == m["sha256"]
    A = np.asarray(Image.open(img))
    h, w = A.shape
    assert (w, h) == (m["scan"]["width"], m["scan"]["rows"]) and A.dtype == np.uint16
    return m, A


def measure(m, A):
    t = m["task"]
    x, y = m["center_px"]
    s = m["scan"]["settings"]
    d = m["feature_px"]
    pix = m["d"] / d
    g = m["metrics"]["truth"]
    size = {
        1: d * 3,
        2: d * 2.6,
        3: 41 / pix,
        4: 5.5 / pix,
        5: 4.2 * d,
        6: d * 1.62,
        7: d * 1.62,
        8: max(d * 4, 1.55 * g.get("electrode_gap", 0) * 1e6 / pix),
        9: 5 * g.get("lattice_period", 0) * 1e6 / pix,
    }[t]
    h, w = A.shape
    L = min(max(round(size / 2) * 2, 64), h, w)
    l = min(w - L, max(0, round(x - L / 2)))
    u = min(h - L, max(0, round(y - L / 2)))
    C = A[u : u + L, l : l + L]
    Y, X = np.ogrid[:L, :L]
    X = X + 0.5 - (x - l)
    Y = Y + 0.5 - (y - u)
    rad = np.hypot(X, Y)
    B = ndi.gaussian_filter(C.astype("f") / 257.0, 0.85)

    def avg(mask):
        return np.mean(B[mask])

    def med(mask):
        return np.median(B[mask])

    def mad(z):
        return np.median(np.abs(z - np.median(z)))

    if t in (1, 2, 5, 8):
        # Sample at the same vertical coordinate as the particle on the wire and finger specimens.
        region = (
            (np.abs(Y) < 0.38 * d) & (np.abs(X) > 0.69 * d) & (np.abs(X) < 1.25 * d)
        )
        contrast = avg(rad < 0.46 * d) - med(region)
        peak = np.percentile(B[rad < 0.55 * d], 94) - med(region)
        score = max(contrast, peak)
        note = "particle contrast, grey levels"
        test = score > 12
    elif t == 3:
        # The longest axis is obtained directly from the image.
        z = []
        for ax, bx in [(X, Y), (Y, X)]:
            stripe = np.abs(ax) < 5 / pix
            z.append(
                med(stripe & (np.abs(bx) > 0.9 * d) & (np.abs(bx) < 1.9 * d))
                - med(stripe & (np.abs(bx) < 0.28 * d))
            )
        score = max(z)
        note = "slot contrast, grey levels"
        test = score > 4
    elif t == 4:
        width = g["m4_w"] * 1e6 / pix
        core = np.abs(X) < 0.37 * width
        ref = core & (np.abs(Y) > d * 0.9) & (np.abs(Y) < d * 2)
        gap = core & (np.abs(Y) < d * 0.28)
        score = abs(med(ref) - med(gap))
        note = "gap vs wire, grey levels"
        test = score > 7
    elif t in (6, 7):
        # Evaluate all four sides away from the corners.
        z = []
        for ax, bx in [(X, Y), (Y, X)]:
            for direction in [-1, 1]:
                v = direction * ax / d
                stripe = np.abs(bx) < 0.37 * d
                a = B[stripe & (v > 0.30) & (v < 0.46)]
                b = B[stripe & (v > 0.54) & (v < 0.66)]
                z.append(abs(np.median(a) - np.median(b)) + abs(mad(a) - mad(b)))
        score = min(z)
        note = "weakest edge, grey levels"
        test = score > 2.5
    else:
        pitch = g["lattice_period"] * 1e6 / pix
        z = []
        for proj in [np.mean(B, axis=1), np.mean(B, axis=0)]:
            ft = abs(np.fft.rfft((proj - proj.mean()) * np.hanning(L), n=4096))
            ft[: round(4096 / pitch * 0.54)] = 0
            j = round(4096 / pitch)
            z.append(
                max(ft[round(j * 0.93) : round(j * 1.07) + 1]) / max(max(ft), 1e-4)
            )
        score = min(z)
        note = "relative lattice peak"
        test = score > 0.68
    q = m["metrics"]["defects"][0]
    flags = all(q[k] for k in ["inView", "big", "sharp"])
    return [l, u, l + L, u + L], round(float(score), 4), note, bool(test and flags)


def board(records, target):
    cols = 6
    N = len(records)
    box = 204
    ht = box + 28
    out = Image.new("RGB", (cols * box, math.ceil(N / cols) * ht), "white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    pen = ImageDraw.Draw(out)
    for j, (uid, img, v, ok) in enumerate(records):
        x = box * (j % cols)
        y = ht * (j // cols)
        a, b = np.percentile(img[::2, ::2], [0.1, 99.9])
        a = max(0, a - 1900)
        b = min(65535, b + 1600)
        im = Image.fromarray(
            np.clip((img.astype("f") - a) * 255 / (b - a), 0, 255).astype("uint8")
        )
        out.paste(im.resize((box - 3, box - 3), Image.Resampling.LANCZOS), (x, y))
        pen.text(
            (x + 4, y + box + 2),
            uid + "   %.2f" % v,
            fill="#145045" if ok else "#d83612",
            font=font,
        )
    out.save(target, quality=93)


def process(root, path):
    path.mkdir(exist_ok=True, parents=True)
    rows = []
    uids = defaultdict(list)
    for f in sorted(Path(root).glob("*/*.json")):
        m, A = read(f)
        bb, v, note, ok = measure(m, A)
        l, u, r, b = bb
        rec = dict(
            uid=m["uid"], task=m["task"], score=v, metric=note, screen=ok, bbox=bb
        )
        rows.append(rec)
        uids[m["task"]].append((m["uid"], A[u:b, l:r].copy(), v, ok))
        if not ok:
            print("check", rec)
    if not rows:
        return
    for t, rs in uids.items():
        board(rs, path / ("task%02d.jpg" % t))
    with open(path / "review.csv", "w") as f:
        a = csv.DictWriter(f, fieldnames=rows[0])
        a.writeheader()
        a.writerows(rows)
    print("summary", len(rows), "pass", sum(r["screen"] for r in rows))


if __name__ == "__main__":
    process(
        sys.argv[1] if len(sys.argv) > 1 else "dataset",
        Path(sys.argv[2] if len(sys.argv) > 2 else "review"),
    )
