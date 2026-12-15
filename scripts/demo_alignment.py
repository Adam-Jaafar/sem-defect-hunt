"""Make an offline before/after figure and a CSV of each exposure."""
import csv
from math import hypot
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_alignment import ROOT, SimulatedField, synthetic
from sem_defect_hunt.image_control import Settings, optimize_sem


def main():
    field = SimulatedField(synthetic(), seed=1)
    frames = []

    def capture(request):
        frame = field(request)
        frames.append(frame)
        return frame

    result = optimize_sem(capture, Settings(.01008, brightness=-35, contrast=72,
                                            stig_x=.14, stig_y=-.13))
    output = ROOT / "outputs" / "demo"
    output.mkdir(parents=True, exist_ok=True)
    rows = [dict(frame=t.index, phase=t.phase, **asdict(t.actual), **asdict(t.quality))
            for t in result.trace]
    with (output / "trace.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Show raw simulated arrays on one fixed 16-bit intensity scale.
    ink, accent, gray = "#142f45", "#00796e", "#496579"
    fig = plt.figure(figsize=(11, 6.4), facecolor="white")
    fig.text(.055,.929,"SEM 3.2     /     OFFLINE SIMULATION", color=accent, size=10, weight="bold")
    fig.text(.055,.861,f"A single alignment in {result.frames_used} frames", color=ink, size=21, weight="bold")
    fig.text(.055,.813,f"Known focus {field.true_focus*1000:.3f} mm. Both target stigmator settings are zero. All views share the same intensity scale.",
             size=10.5, color=gray)
    stages = [("Initial view", "initial"), ("Exposure adjusted", "exposure"),
              ("Focused", "fine_focus"), ("Stigmators verified", "verify_stig")]
    for i,(name,phase) in enumerate(stages):
        t = next(obs for obs in result.trace if obs.phase == phase)
        s = t.actual
        x = .055 + .227*i
        fig.text(x,.739, f"{t.index:02}   {name}", color=ink, size=10.5, weight="bold")
        ax = fig.add_axes([x,.446,.208,.268])
        ax.imshow(frames[t.index-1].image, cmap="gray", vmin=0, vmax=65535, interpolation="nearest")
        ax.set_axis_off()
        fig.text(x,.402, f"Focus    {s.focus_m*1e3:.4f} mm", size=10, color=ink)
        fig.text(x,.365, f"Brightness    {s.brightness:+.0f}     Contrast    {s.contrast:.0f}", size=9.5, color=gray)
        fig.text(x,.328, f"Stig X    {s.stig_x:+.2f}     Y    {s.stig_y:+.2f}", size=9.5, color=gray)
    fig.add_artist(plt.Line2D([.055,.947],[.288,.288], color="#c3d4db", lw=1))
    first, last = result.trace[0], result.trace[-1]
    def error(t):
        return abs(t.actual.focus_m - field.true_focus) * 1e6
    def stig_error(t):
        return hypot(t.actual.stig_x, t.actual.stig_y)
    summary = [
        (f"{first.quality.low_clip:.1%} → {last.quality.low_clip:.1%}", "Pixels near black"),
        (f"{error(first):.0f} → {error(last):.1f} µm", "Absolute focus error"),
        (f"{stig_error(first):.3f} → {stig_error(last):.3f}", "Stigmator error magnitude"),
    ]
    for i,(value,label) in enumerate(summary):
        fig.text(.055+.306*i,.198,value,weight="bold",color=accent,size=17)
        fig.text(.055+.306*i,.146,label,color=ink,size=10.5)
    fig.text(.055,.062,"Illustrative synthetic texture with added blur and noise. No microscope connection or challenge result.",size=9.3,color=gray)
    fig.savefig(output / "SEM_Alignment_Demo.png",dpi=144)
    plt.close(fig)
    print(result.status, result.stigmation, result.frames_used, "frames")
    print("Results in", output)


if __name__ == "__main__":
    main()
