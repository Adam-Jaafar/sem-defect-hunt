"""Sandbox frame panels (display only: percentile contrast stretch) for the report: before/after pairs (real sandbox frames, contrast stretched for display)."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REH, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
TEXT, TEXT2 = "#191919", "#666666"

def load(run, f):
    a = np.asarray(Image.open(REH / run / "frames" / f)).astype(float)
    lo, hi = np.percentile(a, [1, 99.5])
    log = json.load(open(REH / run / "rehearsal.json"))["log"]
    e = next((x for x in log if x.get("kind") == "frame" and x.get("file") == f), {})
    return ((a - lo) / max(hi - lo, 1e-9)).clip(0, 1), e.get("mag")

def pair(name, title, left, right, note=None):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"wspace": 0.04})
    for k, (ax, (run, f, cap)) in enumerate(zip(axs, (left, right))):
        img, mag = load(run, f)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        if note and k == 0:
            (u, v), txt = note
            ax.annotate(txt, (u, v), (u + 0.02 * img.shape[1], v - 0.3 * img.shape[0]), color="white", fontsize=9,
                        arrowprops=dict(arrowstyle="->", color="white", lw=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"{cap}" + (f"  ({int(round(mag))}x)" if mag else ""), fontsize=9.5, color=TEXT, loc="left")
    fig.suptitle(title, x=0.125, ha="left", fontsize=10.5, fontweight="bold", color=TEXT, y=1.0)
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

pair("fig5_frames_cone.png", "Cone-angle, metalens seed 731: line focus vs after stigmation",
     ("2026-12-16_0411_hunt-cone-angle_nj_cone_s731", "021_measure.png", "before: stripes at a focal line"),
     ("2026-12-16_0450_hunt-cone-angle_nj_cone_s731", "061_measure.png", "after: ring scan + fine stage"))
pair("fig3_frames_track.png", "Track-crack, asic seed 11: survey frame before and after the focus walk",
     ("2026-12-16_0107_hunt-track-crack_nj_fsm_s11", "010_survey.png", "before: bracket on one charging field"),
     ("2026-12-16_0150_hunt-track-crack_nj_fsm_s11", "011_survey.png", "after: bracket on fresh fields"))
pair("fig4_frames_particle.png", "Particle-find, mems seed 11: last frame of each run",
     ("2026-12-16_0116_hunt-particle-find_nj_particle_mems_s11", "040_verify.png", "before: after 15 focus/stig frames"),
     ("2026-12-16_0149_hunt-particle-find_nj_particle_mems_s11", "013_zoom.png", "after: answered from the zoom frame"),
     note=((530, 384), "charged dark box"))
pair("fig2_frames_measure.png", "Measurements read from single frames",
     ("2026-12-16_0058_hunt-patch-unetched_nj_square_s7", "008_survey.png", "patch-unetched s7: square, 22.8 um"),
     ("2026-12-16_0332_hunt-particle-size_nj_particle_mems_s7", "022_measure.png", "particle-size mems s7: 12.07 um"))
print("ok")
