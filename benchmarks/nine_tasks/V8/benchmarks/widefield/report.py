"""A compact summary plus visual QC atlas, entirely from measured metadata and original pixels."""

from pathlib import Path
import csv, sys
from statistics import median
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.lib import colors
from PIL import Image
from io import BytesIO

for s, b in [("Regular", ""), ("Bold", "-Bold")]:
    pdfmetrics.registerFont(
        TTFont(s, "/usr/share/fonts/truetype/dejavu/DejaVuSans" + b + ".ttf")
    )
ink = "#142F40"
gray = "#425D68"
teal = "#006C69"
light = "#C7D7DA"
gold = "#A14312"
W = 635
H = 824


def txt(x, y, s, z=10, b=False, color=ink, align="left"):
    c.setFont("Bold" if b else "Regular", z)
    c.setFillColor(colors.HexColor(color))
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[
        align
    ](x, H - y, str(s))


def para(x, y, s, width=564, z=10.0, lead=14.2, color=gray):
    for line in simpleSplit(s, "Regular", z, width):
        txt(x, y, line, z, False, color)
        y += lead
    return y


def rule(y, x=34, end=601, col=light):
    c.setStrokeColor(colors.HexColor(col))
    c.setLineWidth(0.65)
    c.line(x, H - y, end, H - y)


def img(a, x, y, w, h):
    f = BytesIO()
    a.save(f, format="JPEG", quality=91)
    f.seek(0)
    c.drawImage(ImageReader(f), x, H - y - h, width=w, height=h)


def head(s, n):
    txt(34, 30, "VIRTUAL SEM     /     WIDE-FIELD ACQUISITION", 8.4, True, teal)
    txt(601, 30, "15 DEC 2026     •     " + str(n).zfill(2), 8.4, True, gray, "right")
    rule(41)
    txt(34, 73, s, 22, True)


def foot():
    rule(787)
    txt(
        34,
        803,
        "Virtual SEM 1.15.0   /   Diogo Aguiam and Joana Santos, INL",
        8.1,
        False,
        gray,
    )
    txt(601, 803, "Offline simulation   •   No submissions", 8.1, True, teal, "right")
    c.showPage()


def read(p):
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))


def small(a):
    return Image.fromarray((np.asarray(a).astype(np.uint16) >> 8).astype("uint8"))


def center(r):
    s = r["target_quantity"]
    if s == "taper_rad":
        return f"{float(r['angle_deg']):.1f}°"
    if s in ["diameter_um", "side_um"]:
        return f"{float(r['target_value']):.1f} µm"
    return f"{float(r['nominal_hfw_um']):.1f} µm"


def create(p, tar):
    global c
    c = Canvas(str(tar), pagesize=(W, H), pageCompression=1)
    c.setTitle("Virtual SEM | Nine-task image collection and crop atlas")
    rows = read(p / "manifest.csv")
    tasks = read(p / "tasks.csv")
    groups = {t: [r for r in rows if int(r["task"]) == t] for t in range(1, 10)}
    a = lambda k: [float(r[k]) for r in rows]
    n = len(rows)
    ok = sum(r["screen"] == "True" for r in rows)
    head("Nine tasks at lower magnification", 1)
    para(
        34,
        97,
        f"{n} independent specimen seeds produced {n} full fields and {n} matched crops. Each seed contributes one target. All labels come from the local Virtual SEM engine. No competition answer was sent.",
    )
    for t in range(1, 10):
        R = groups[t][0]
        x = 34 + (t - 1) % 3 * 192
        y = 136 + (t - 1) // 3 * 165
        txt(x, y, f"{t:02d}   {R['label']}", 9.4, True)
        txt(x + 181, y, "n = " + str(len(groups[t])), 8.4, True, teal, "right")
        A = Image.open(p / R["full_frame"])
        img(small(A), x, y + 7, 181, 135.75)
        px = x + float(R["center_x_px"]) * 181 / A.width
        py = y + 7 + float(R["center_y_px"]) * 181 / A.width
        c.setLineWidth(1.9)
        c.setStrokeColor(colors.HexColor("#EC6D20"))
        c.line(px - 4, H - y - 143.8, px + 4, H - y - 143.8)
        c.line(x + 182, H - py - 4, x + 182, H - py + 4)
    txt(
        34,
        628,
        "The orange guides indicate the target. Each panel shows the entire first field for that task.",
        9.1,
        False,
        gray,
    )
    rule(643)
    txt(34, 666, "How to use the labels", 13, True)
    y = para(
        34,
        686,
        "For the six location tasks, use the full frame and the target point. For tasks 2 and 7, use the calibrated size. The simulator supplies the task 9 angle. The top-down image confirms the test array, while the sidewall angle still needs independent validation.",
    )
    para(
        34,
        y + 9,
        "This collection contains only positive fields, acquired with known target locations. It cannot establish search success, false-positive rates or model accuracy on new remote specimens.",
        color=gold,
    )
    foot()
    head("Coverage and acquisition time", 2)
    para(
        34,
        97,
        "All fields used the ETD detector at 15 kV, 5 µs dwell and zero tilt. Each file stores a 512 × 384 grayscale image at 16 bits. Field width varies with feature size and seed.",
    )
    columns = [34, 219, 317, 390, 468, 533, 600]
    for i, (x, h) in enumerate(
        zip(
            columns,
            ["Task", "Fields", "HFW (µm)", "Setup", "Scan + read", "Save", "Total"],
        )
    ):
        txt(x, 153, h, 8.6, True, teal, "left" if not i else "right")
    rule(161)
    for i, r in enumerate(tasks):
        y = 180 + i * 23
        vals = [
            str(i + 1) + "   " + r["name"],
            r["n"],
            f"{float(r['hfw_min_um']):.1f}–{float(r['hfw_max_um']):.1f}",
        ] + [
            "%.2f" % float(r[k])
            for k in [
                "median_setup_s",
                "median_scan_read_s",
                "median_encode_s",
                "median_total_s",
            ]
        ]
        for j, (x, v) in enumerate(zip(columns, vals)):
            txt(x, y, v, 9.2, j == 6, ink, "left" if not j else "right")
        rule(y + 7)
    para(
        34,
        391,
        "Times are median wall seconds per retained frame. Setup includes specimen creation, focus and alignment. Scan + read includes rendering and 16-bit transfer. Save includes PNG encoding and hashing. Component medians do not necessarily add to the median total.",
        z=9.2,
        lead=13,
    )
    dur = sum(a("total_s"))
    text = f"Median {median(a('total_s')):.2f} s per field    /    {dur / 60:.1f} min summed acquisition time"
    txt(34, 449, text, 12, True, teal)
    para(
        34,
        469,
        "Timings exclude launch, rejected pilots, visual review, packaging and training. Software rendering shares CPU time with other work. These figures describe acquisition at known coordinates. They do not time an autonomous hunt.",
        z=9.4,
        lead=13,
    )
    rule(516)
    txt(34, 538, "What changed after the first pass", 12, True)
    y = para(
        34,
        557,
        "Five of nine uncorrected pilot frames passed all instrument checks. Accounting for the 82 µm mount offset fixed focus. Refreshing the detector cache before each scan suppressed the previous field’s residual image. A smaller calculation grid saves rendering work but reduces the pixel count across small details.",
        z=9.6,
        lead=13.6,
    )
    N = [sum(r["split"] == k for r in rows) for k in ("train", "validation", "test")]
    y = para(
        34,
        y + 9,
        f"The simulator checked visibility, size and focus for all {n} fields. The pixel screen flagged {n - ok} for closer inspection. The split contains {N[0]} training, {N[1]} validation and {N[2]} test seeds. Each crop follows its parent frame. Keep label metadata outside the model input.",
        z=9.6,
        lead=13.6,
    )
    txt(34, y + 16, "Separate remote sandbox check", 12, True)
    para(
        34,
        y + 35,
        "The 191 remote images cover 50 seeds. Review identified 30 distinct particles across 10 seeds. Each location and size pair describes one object. No remote positives qualified for tasks 3–9. These observations remain separate from the simulator-labeled training set.",
        z=9.6,
        lead=13.6,
    )
    txt(
        34,
        773,
        "Source    https://virtual-sem-hackathon.bracara-photonics.com/     •     Offline simulator downloaded 15 Dec 2026",
        8.0,
        False,
        gray,
    )
    foot()
    head("Detector gain and label checks", 3)
    ex = read(Path("qc/exposure.csv"))
    low = read(Path("low/manifest.csv"))
    assert len(ex) == len(rows) == len(low)

    def pct(t, k):
        return median(float(i[k]) for i in ex if i["task"] == str(t))

    duration = sum(float(r["total_s"]) for r in low)
    para(
        34,
        96,
        f"Each specimen was scanned again at the same location, field width, focus, dwell and beam voltage. The two series contain {len(ex) * 2} full fields from {len(ex)} seeds. Both views of a seed stay in the same split.",
    )
    for idx, uid in enumerate(["T08_002", "T09_007"]):
        for side, k in enumerate([p, Path("low")]):
            arr = rows if side == 0 else low
            row = next(i for i in arr if i["uid"] == uid)
            x = 34 + 287 * side
            y = 147 + 178 * idx
            label = [
                "Standard   /   50% contrast, 0% brightness",
                "Lower gain   /   15% contrast, −12% brightness",
            ][side]
            txt(x, y, label, 9, True, teal)
            A = small(Image.open(k / row["full_frame"]))
            img(A.crop((0, 65, 512, 325)), x, y + 7, 278, 141.18)
            txt(
                x,
                y + 161,
                uid
                + "    •    "
                + format(float(row["white_clip_pct"]), ".3f")
                + "% of full frame at white limit",
                8.5,
                False,
                gray,
            )
    rule(499)
    txt(34, 520, "Lower gain preserves detail at the brightest sites", 12.0, True)
    y = para(
        34,
        539,
        f"The median fraction of white-clipped pixels fell from {pct(8, 'orig_white_pct'):.2f}% to {pct(8, 'low_white_pct'):.3f}% for gaps and from {pct(9, 'orig_white_pct'):.2f}% to {pct(9, 'low_white_pct'):.3f}% for pillars. Lower gain reduces visible contrast. Use the original 16-bit data and stretch the display if needed. Both images above use the same grayscale mapping.",
        z=9.5,
        lead=13,
    )
    para(
        34,
        y + 5,
        f"The second series took {duration / 60:.1f} min of summed acquisition time. The runs had different CPU loads, so the timing difference cannot be attributed to detector gain.",
        z=9.5,
        lead=13,
    )
    txt(34, 633, "Do the image dimensions agree with the labels?", 12, True)
    q = read(p / "pixel_check.csv")

    def errs(t):
        return [float(r["abs_error_pct"]) for r in q if int(r["task"]) == t]

    y = para(
        34,
        653,
        f"Using the supplied center, radial intensity gradients gave {sum(k <= 4 for k in errs(2))}/33 particle diameters within 4% of the nominal value. Median absolute error was {median(errs(2)):.2f}%. All {sum(k <= 3 for k in errs(7))} film sides were within 3%, with {median(errs(7)):.2f}% median error. Array pitch had {median(errs(9)):.2f}% median error. This checks the lattice spacing only.",
        z=9.6,
        lead=13.2,
    )
    para(
        34,
        y + 9,
        "On etched square T06_019, an initial 28-pixel strip picked up a neighboring ring and returned 34.28 µm. A 64-pixel strip recovered 31.00 µm, matching the label. The wider strip was selected after inspecting that image. This is a calibration check at known sites.",
        z=9.6,
        lead=13.2,
    )
    txt(
        34,
        771,
        "The following nine pages show all standard-gain crops. Use the viewer to compare exposures.",
        8.4,
        True,
        teal,
    )
    foot()
    notes = [
        "The circular particle should stand apart from smaller specks.",
        "The diameter label is the nominal sphere diameter. A sampled rim can shift the apparent size.",
        "The narrow slot lies within the pad. The size check uses a 15 µm reference length.",
        "The gap crosses the whole wire. The size check uses the M4 wire width.",
        "The particle lies across the gap between two adjacent wires.",
        "The dark square exposes substrate where film and pillars are absent.",
        "The bright square represents intact film with the pillars absent.",
        "Look between the fingers for the particle on the floor of the gap.",
        "The angle is a simulator label. The pixel check tests array periodicity only.",
    ]
    for t in range(1, 10):
        g = groups[t]
        head(f"{t:02d}    {g[0]['label']}", t + 3)
        para(34, 96, tasks[t - 1]["goal"], z=10, lead=13)
        tag = (
            "angle from vertical"
            if t == 9
            else "diameter"
            if t == 2
            else "side length"
            if t == 7
            else "full-frame field width"
        )
        txt(
            34,
            126,
            "Each caption gives the sample number and " + tag + ".",
            9.3,
            True,
            teal,
        )
        for j, r in enumerate(g):
            x = 34 + 95.3 * (j % 6)
            y = 139 + 102.2 * (j // 6)
            A = np.asarray(Image.open(p / r["crop"]))
            lo, hi = np.percentile(A[::2, ::2], [0.1, 99.9])
            lo = max(0.0, lo - 1900)
            hi = min(65535.0, hi + 1600)
            B = Image.fromarray(
                np.clip((A.astype("f") - lo) * 255 / (hi - lo), 0, 255).astype("uint8")
            )
            img(B, x, y, 86, 86)
            txt(x, y + 96, r["uid"][-3:], 7.7, True, ink)
            txt(x + 86, y + 96, center(r), 7.7, False, gray, "right")
        txt(34, 763, notes[t - 1], 8.6, True, ink)
        txt(
            34,
            777,
            "Crops use a display-only contrast stretch and different physical scales. The PNGs retain the original detector values.",
            7.9,
            False,
            gray,
        )
        foot()
    c.save()


if __name__ == "__main__":
    create(Path(sys.argv[1]), Path(sys.argv[2]))
