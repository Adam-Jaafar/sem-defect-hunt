from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json


def plate(files, target):
    titles = [
        "Loose particle",
        "Particle diameter",
        "Cracked pad",
        "Open M4 track",
        "Short across M3 wires",
        "Missing pillars and film",
        "Unetched film",
        "Particle in electrode gap",
        "Pillar test array",
    ]
    im = Image.new("RGB", (1672, 1528), "white")
    dr = ImageDraw.Draw(im)
    txt = lambda x, y, q, a, b=False, color="#153247": dr.text(
        (x, y),
        q,
        font=ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans"
            + ("-Bold" if b else "")
            + ".ttf",
            a,
        ),
        fill=color,
    )
    txt(38, 19, "Virtual SEM   /   Nine inspection tasks", 40, True)
    txt(
        40,
        80,
        "Each panel shows the full field. Orange guides mark the target coordinates. The last panel shows the array used for taper.",
        22,
    )
    for f in sorted(files):
        m = json.loads(f.read_text())
        t = m["task"] - 1
        x = 40 + (t % 3) * 540
        y = 134 + (t // 3) * 445
        p = Image.open(f.with_suffix(".png"))
        img = p.point(lambda x: x / 256).convert("L")
        im.paste(img.resize((512, 384), Image.Resampling.LANCZOS), (x, y + 36))
        txt(x, y, ("%02d  " % (t + 1)) + titles[t], 21, True)
        s = m["scan"]["settings"]
        fw = s["hfw"] * 1e6
        text = "%s×   %s µm" % (str(round(s["mag"])), format(fw, ".1f"))
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        dr.text(
            (x + 512 - dr.textlength(text, font), y + 4),
            text,
            font=font,
            fill="#1c5462",
        )
        a, b = m["center_px"]
        a = x + a * 512 / img.width
        b = y + 36 + b * 512 / img.width
        for r in (
            (a - 11, y + 420, a + 11, y + 424),
            (x + 512, b - 11, x + 516, b + 11),
        ):
            dr.rectangle(r, fill="#E65E19")
    dr.line((40, 1476, 1632, 1476), fill="#88A7AE", width=1)
    txt(
        40,
        1488,
        "Virtual SEM 1.15.0   ·   Diogo Aguiam and Joana Santos, INL   /   Offline acquisition   ·   15 kV   ·   ETD   ·   5 µs per pixel   ·   HFW in µm",
        18,
    )
    im.save(target)


if __name__ == "__main__":
    plate(Path("dataset").glob("*/*_001.json"), Path("out/SEM_Nine_Wide_Fields.png"))
