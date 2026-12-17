"""Specimen atlas figures and table for report/alignment/sandbox/README.md, section 6.

    python report/alignment/sandbox/atlas_figure.py

Reads outputs/sandbox/atlas/<specimen>.npz / .json (from scripts/sandbox_specimen_atlas.py),
copies the JSON to data/atlas/, and writes:
  atlas/overview_<mag>x.png  - all specimens at one magnification
  atlas/<specimen>.png       - 100x / 2000x / 10,000x (+ coated) and the 10,000x focus and stig probes
  data/atlas/atlas_table.md  - one row per specimen
Offline only.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "outputs" / "sandbox" / "atlas"
OUT = HERE / "atlas"
DATA = HERE / "data" / "atlas"
ORDER = ("mems", "cpu", "insect", "dielectric", "tpp", "pic", "optics", "resist", "soimems",
         "photonic", "asic", "metalens")
NAMES = {"mems": "MEMS device", "cpu": "CPU die", "insect": "Insect biosurface", "dielectric": "Dielectric SiO2 on Si",
         "tpp": "TPP 3D prints", "pic": "Photonic IC (SOI)", "optics": "Diffractive optics", "resist": "Photoresist on Si",
         "soimems": "SOI MEMS sensor", "photonic": "Photonic IC (SiN)", "asic": "Mixed-signal ASIC",
         "metalens": "TiO2 metalens"}
MAGS = (100, 2000, 10000)
BLUE, GREY, TEXT, TEXT2 = "#257de0", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 110,
                     "figure.facecolor": "white"})


PSR_MIN = 10.0
SAT_MAX = 0.90  # a sweep with more than 90 % white or black pixels in any frame is not usable


def sweep_exposure(rec: dict) -> tuple[bool, str]:
    """Is the 10,000x fast-scan sweep usable, and a short note on its exposure."""
    frames = rec["sweep"] + rec["stig"] + [rec["stig_ref_frame"]]
    w, b = max(f["sat_hi"] for f in frames), max(f["sat_lo"] for f in frames)
    if w > SAT_MAX:
        return False, f"{100 * w:.0f}% white"
    if b > SAT_MAX:
        return False, f"{100 * b:.0f}% black"
    notes = ([f"up to {100 * w:.0f}% white"] if w > 0.05 else []) + ([f"up to {100 * b:.0f}% black"] if b > 0.05 else [])
    return True, ", ".join(notes)


def focus_shift(imgs, rec: dict) -> tuple[float, float, float]:
    """Image shift between the -25 um and +25 um focus frames (10,000x fast scan), in nm, with the
    phase-correlation peak-to-sidelobe ratio. Hann window; integer pixels (1 px = field / 256)."""
    a, b = imgs["f-25"].astype(float), imgs["f+25"].astype(float)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    r = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    c = np.fft.fftshift(np.abs(np.fft.ifft2(r / np.maximum(np.abs(r), 1e-12))))
    k = np.unravel_index(int(np.argmax(c)), c.shape)
    side = np.ones_like(c, bool)
    side[max(k[0] - 5, 0):k[0] + 6, max(k[1] - 5, 0):k[1] + 6] = False
    psr = float((c[k] - c[side].mean()) / c[side].std())
    px_nm = rec["mags"]["10000"]["hfw_um"] * 1e3 / a.shape[1]
    return (k[1] - c.shape[1] // 2) * px_nm, (k[0] - c.shape[0] // 2) * px_nm, psr


def stretch(img: np.ndarray) -> np.ndarray:
    a = ndi.median_filter(img.astype(float), 3)
    lo, hi = np.percentile(a, [0.5, 99.5])
    if hi - lo < 1.0:  # uniform frame (fully saturated or black): show it as it is
        return np.clip(a / 65535.0, 0, 1)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def show(ax, img, title: str) -> None:
    ax.imshow(stretch(img), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=8.5, loc="left", color=TEXT)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():  # light frame, so a fully white or black field is still visible as a frame
        s.set_visible(True)
        s.set_color("#bdbdbd")
        s.set_linewidth(0.8)


def mag_title(rec: dict, mag: int) -> str:
    m = rec["mags"][str(mag)]
    flags = []
    if m["charging"]:
        flags.append("charging")
    if m["sat_hi"] > 0.05:
        flags.append(f"{100 * m['sat_hi']:.0f}% white")
    if m["contrast"] >= 99:
        flags.append("autoCB at ceiling")
    return f"{mag:,}x · field {m['hfw_um']:.0f} µm" + ("\n" + ", ".join(flags) if flags else "\n ")


def per_specimen(spec: str, rec: dict, imgs) -> None:
    coated = "coated" in imgs.files
    ncol = 3 + coated + 1
    fig = plt.figure(figsize=(3.3 * ncol, 3.4))
    gs = fig.add_gridspec(1, ncol, width_ratios=[1] * (ncol - 1) + [1.1])
    for i, mag in enumerate(MAGS):
        show(fig.add_subplot(gs[0, i]), imgs[f"m{mag}"], mag_title(rec, mag))
    if coated:
        c = rec["coated_10000"]
        show(fig.add_subplot(gs[0, 3]), imgs["coated"],
             f"10,000x after Au coat\ncharging {'yes' if c['charging'] else 'no'}, {rec['coat']['vent_s'] + rec['coat']['coat_s'] + rec['coat']['pump_s'] + rec['coat']['beam_s']:.1f} s")
    ax = fig.add_subplot(gs[0, ncol - 1])
    df = [r["df_um"] for r in rec["sweep"]]
    p = np.array([r["provider"] for r in rec["sweep"]])
    norm = p.max() if p.max() > 0 else 1.0
    ax.plot(df, p / norm, color=BLUE, marker="o", ms=3.5, lw=1.6, label="focus sweep")
    for r in rec["stig"]:
        ax.plot(0, r["provider"] / norm, marker="x" if r["axis"] == "stigX" else "+", color=TEXT2, ms=7, ls="none")
    ax.plot(0, rec["stig_ref_frame"]["provider"] / norm, marker="s", mfc="none", color=TEXT2, ms=6, ls="none")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Focus offset from autoFocus (µm)")
    ok, note = sweep_exposure(rec)
    sub = (f"peak/floor {rec['focus_contrast']:.1f}, stig ±0.3 drop {100 * rec['stig_drop']:.0f}%"
           + (f"\n{note}" if note else "")) if ok else f"not usable: fast-scan frames {note}"
    ax.set_title("10,000x sharpness (provider metric, fast scan)\n" + sub, fontsize=8.5, loc="left", color=TEXT)
    ax.text(0.60, 0.84, "x / + : stigX / stigY ±0.3\n□ : back at reference", transform=ax.transAxes,
            fontsize=7.5, color=TEXT2)
    fig.suptitle(f"{NAMES[spec]} ({spec}), seed {rec['seed']}, stage centre", x=0.01, ha="left",
                 fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / f"{spec}.png")
    plt.close(fig)


def overview(recs: dict, all_imgs: dict, mag: int) -> None:
    specs = [s for s in ORDER if s in recs]
    n = len(specs)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.9 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, s in zip(np.atleast_1d(axes).ravel(), specs):
        ax.axis("on")
        show(ax, all_imgs[s][f"m{mag}"], f"{NAMES[s]}\n" + mag_title(recs[s], mag).split("\n")[1])
    fig.suptitle(f"All specimens at {mag:,}x (field {127000 / mag:.0f} µm), seed 11, stage centre, "
                 "after autoCB / autoFocus", x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / f"overview_{mag}x.png")
    plt.close(fig)


def table(recs: dict, all_imgs: dict) -> list[str]:
    head = ("| Specimen | Charging 2000x / 10,000x | White pixels 10,000x | autoCB C at 10,000x | "
            "Fast-scan sweep | Focus peak/floor 10,000x | Stig ±0.3 drop | Image shift, focus -25 to +25 µm (nm) | "
            "autoFocus - stage WD (µm) | After Au coat |")
    out = [head, "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    for s in ORDER:
        if s not in recs:
            continue
        r = recs[s]
        m2, m10 = r["mags"]["2000"], r["mags"]["10000"]
        wd = r["stage"]["wd"] if isinstance(r.get("stage"), dict) else 0.01
        ok, note = sweep_exposure(r)
        if ok:
            dx, dy, psr = focus_shift(all_imgs[s], r)
            shift = f"{np.hypot(dx, dy):.0f}" if psr >= PSR_MIN else f"n/a (PSR {psr:.0f})"
            fc, sd = f"{r['focus_contrast']:.1f}", f"{100 * r['stig_drop']:.0f}%"
        else:
            shift = fc = sd = "n/a"
        sweep = ("usable" + (f", {note}" if note else "")) if ok else f"not usable ({note})"
        coat = "-"
        if "coated_10000" in r:
            c = r["coated_10000"]
            coat = f"charging {'yes' if c['charging'] else 'no'}, white {100 * c['sat_hi']:.0f}%"
        out.append(f"| {NAMES[s]} | {'yes' if m2['charging'] else 'no'} / {'yes' if m10['charging'] else 'no'} | "
                   f"{100 * m10['sat_hi']:.0f}% | {m10['contrast']:.0f} | {sweep} | {fc} | "
                   f"{sd} | {shift} | {(m10['focus'] - wd) * 1e6:+.0f} | {coat} |")
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    recs, all_imgs = {}, {}
    for s in ORDER:
        j, z = SRC / f"{s}.json", SRC / f"{s}.npz"
        if j.is_file() and z.is_file():
            recs[s] = json.loads(j.read_text(encoding="utf-8"))
            all_imgs[s] = np.load(z)
            shutil.copy(j, DATA / j.name)
    for s in recs:
        per_specimen(s, recs[s], all_imgs[s])
    for mag in MAGS:
        overview(recs, all_imgs, mag)
    lines = table(recs, all_imgs)
    (DATA / "atlas_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
