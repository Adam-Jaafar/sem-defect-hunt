"""make_report.py - builds metrology/results/metrology_report.pdf from results/accuracy_eval.json,
the run images and the challenge outcomes. Reproducible, offline: python metrology/make_report.py
Statistics: per case n seeds; bias CI95 = bias +- t(0.975, n-1) * sd / sqrt(n); RMSE = sqrt(bias^2 + sd^2 (n-1)/n).
"""
import json, math, os, textwrap
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); IMG = os.path.join(HERE, "images")
D = json.load(open(os.path.join(RES, "accuracy_eval.json"))); N = D["n_per_case"]; T = stats.t.ppf(0.975, N - 1)
A4 = (8.27, 11.69)

def enrich(r):
    b, s = r["bias_pct"], r["sd_pct"]
    if not (isinstance(s, float) and math.isfinite(s)): s = 0.0
    h = T * s / math.sqrt(N)
    return dict(r, ci_lo=b - h, ci_hi=b + h, rmse=math.sqrt(b * b + s * s * (N - 1) / N), signif=abs(b) > h and s > 0)

ORIG = [enrich(r) for r in D["original"]]; EXT = [enrich(r) for r in D["extended"]]

def page_text(pdf, title, paras, fs=9.5):
    f = plt.figure(figsize=A4); f.text(0.07, 0.95, title, fontsize=15, weight="bold", va="top")
    y = 0.91
    for p in paras:
        if p.startswith("##"): y -= 0.012; f.text(0.07, y, p[2:].strip(), fontsize=11.5, weight="bold", va="top"); y -= 0.028; continue
        for line in textwrap.wrap(p, 105) or [""]:
            f.text(0.07, y, line, fontsize=fs, va="top", family="DejaVu Sans"); y -= 0.0175
        y -= 0.006
    pdf.savefig(f); plt.close(f)

def page_table(pdf, title, header, rows, note=None, fs=7.2, col_w=None):
    f = plt.figure(figsize=A4); f.text(0.05, 0.96, title, fontsize=13, weight="bold", va="top")
    ax = f.add_axes([0.03, 0.08 if note else 0.04, 0.94, 0.85]); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="center", colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.25)
    for (i, j), c in t.get_celld().items():
        if i == 0: c.set_facecolor("#dde5ee"); c.set_text_props(weight="bold")
    if note: f.text(0.05, 0.05, "\n".join(textwrap.wrap(note, 120)), fontsize=8, va="top")
    pdf.savefig(f); plt.close(f)

def fmt(x, nd=2): return f"{x:+.{nd}f}"

with PdfPages(os.path.join(RES, "metrology_report.pdf")) as pdf:
    # ---------------- 1. summary ----------------
    page_text(pdf, "SEM metrology: methods, results and statistical analysis", [
        "Branch olivia/metrology, repository Adam-Jaafar/sem-defect-hunt. Instrument: Virtual SEM digital twin by Diogo Aguiam and Joana Santos (INL). Role: measurement and metrology (particle size, defect dimensions, angles, accuracy evaluation).",
        "## Summary",
        "1. Sub-pixel edge metrology: erf edge fits, radial particle edges, robust multi-profile side and gap widths, sub-pixel areas, Feret calipers, blurred-box line widths with the blur fixed, tilt-corrected angles, and sidewall-angle geometry for top-down and tilted views.",
        f"2. Accuracy was evaluated against known truth on seeded synthetic SEM frames: blur sigma 2.5 px, Gaussian noise 0.08 on 0.4 contrast, 300 scan-line dashes, 4x supersampled geometry, n = {N} seeds per case. Each bias is reported with a 95 % t-confidence interval (t = {T:.3f}, {N-1} dof), together with the sd and the RMSE.",
        "3. Main result: once the feature spans the minimum pixel count, the method error is far below the challenge tolerances of 3-4 %. Diameters need >= 60 px (bias -0.28 %, sd 0.24 %). Side and gap widths need >= 30 px (|bias| <= 0.23 %). Crack widths need >= 12 px, about 5 sigma (|bias| <= 1 %). Angles are within 1 % up to 0.7 rad of stage tilt.",
        "4. Real-instrument validation: the unetched film side length was measured as 22.77 um and accepted (tolerance 3 %). The particle in try-hunt-particle-find was located and accepted on the second attempt. Two practice tasks failed, for detection reasons rather than measurement reasons (Section 6).",
        "5. Dominant real-world error terms not covered by the synthetic study: scale calibration (hfw and magnification), charging distortion along the slow-scan axis, edge physics, and drift. They are addressed in the uncertainty budget (Section 5).",
        "## Contents",
        "1 Summary   2 Methods   3 Accuracy tables with 95 % CI   4 Figures: bias, variation and minimum span   5 Uncertainty budget (unetched film)   6 Instrument results   7 Limits and recommendations",
        "Reproduce: python metrology/eval_accuracy.py --n 5 --seed 0, then python metrology/make_report.py",
    ])
    # ---------------- 2. methods ----------------
    page_text(pdf, "2. Methods", [
        "## Calibration and conventions",
        "SI units throughout (m, rad). Pixel size p = hfw / width, with hfw read from the server in the same frame (otherwise hfw = 0.127 m / mag). Scan rotation is 0. Edge position is the 50 % point of an erf fit of b + a/2 (1 + erf((x - x0) / (sqrt(2) sigma))). Preprocessing: a 3x3 median filter (scan dashes) and row-offset removal. Stage tilt t foreshortens in-plane lengths along the tilt axis by cos t; tilt_scale() undoes this.",
        "## Particle size and shape",
        "particle_diameter: erf edges along 72 radial profiles, a least-squares circle refit of the centre and a repeat; d = 2 mean(r), u(d) = 2 sd(r) / sqrt(n), Feret from opposite radii. shape_descriptors: half-way threshold mask, sub-pixel area (object fraction of boundary pixels from intensity), equivalent diameter 2 sqrt(A / pi), Feret max/min over 180 caliper directions, ellipse fit, perimeter, circularity 4 pi A / P^2, solidity, aspect ratio.",
        "## Defect dimensions",
        "square_side and gap_width: about 50-150 parallel profiles with two erf edges each, then a robust 3 MAD mean and u = sd / sqrt(n). defect_dimensions: principal axis from the mask covariance and length from the skeleton path. Width comes from 40 perpendicular profiles, each fitted with a blurred box b + a/2 [erf((x - x0 + w/2) / (sqrt(2) s)) - erf((x - x0 - w/2) / (sqrt(2) s))]. s is fixed from step edges at the defect ends, or from a reference edge (psf_sigma); fixing it removes the w-s degeneracy for narrow lines.",
        "## Angles",
        "line_angle: peak of a gradient-magnitude-weighted orientation histogram (strong pixels only), refined within +-5 deg, with tan(theta_true) = tan(theta_img) sy / sx per pixel. Sidewall from the vertical: top-down alpha = atan((r_bottom - r_top) / h) using the ring radii. Tilted with both walls visible: tan alpha = tan t (w_near + w_far) / (w_near - w_far) and h = (w_near - w_far) / (2 sin t). Tilted with the far wall hidden (alpha < t, near-vertical walls): alpha = atan((w_near / h - sin t) / cos t), with h known (0.6 um in the cone-angle brief).",
        "## Statistical treatment",
        f"Each synthetic case is repeated with n = {N} independent seeds (new noise, dash pattern and sub-pixel object offset). Bias% = 100 (mean - truth) / truth; sd% is the sample sd relative to truth; CI95 of the bias = bias +- t(0.975, n-1) sd / sqrt(n). A bias is called significant when the CI excludes 0. RMSE% = sqrt(bias^2 + sd^2 (n-1)/n) is the expected error of a single measurement. Analytic round-trip checks have no noise (sd = 0). With n = 5 the CIs are wide: they bound the bias but resolve differences below about 0.1 % only for large features.",
    ], fs=8.8)
    # ---------------- 3. tables ----------------
    rows = [[r["kind"], r["true_px"], f"{r['mean']:.2f}", fmt(r["bias_pct"]), f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", f"{r['sd_pct']:.2f}", f"{r['rmse']:.2f}", "yes" if r["signif"] else "no"] for r in ORIG]
    page_table(pdf, "3a. Accuracy - original methods (particle diameter, square side, gap width)",
               ["object", "truth [px]", "mean [px]", "bias %", "95 % CI of bias %", "sd %", "RMSE %", "bias signif.?"], rows, fs=8,
               note=f"n = {N} seeds per row; blur sigma 2.5 px, noise 0.08, 300 dashes. 'Significant' = 95 % CI excludes 0. Even significant biases are <= 0.3 % for spans >= 60 px.")
    def case(r): return ", ".join(f"{k}={r[k]}" for k in ("a", "b", "length", "width", "tilt", "blur", "noise") if k in r)
    rows = [[r["method"].replace(" (", "\n("), r["quantity"], case(r), f"{r['true']:.4g}", f"{r['mean']:.4g}", fmt(r["bias_pct"]),
             f"[{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]", f"{r['sd_pct']:.2f}", f"{r['rmse']:.2f}"] for r in EXT]
    page_table(pdf, "3b. Accuracy - extended methods (shape, defect dimensions, angles, image quality)",
               ["method", "quantity", "case", "truth", "mean", "bias %", "95 % CI %", "sd %", "RMSE %"], rows, fs=5.6,
               col_w=[0.2, 0.15, 0.17, 0.07, 0.07, 0.07, 0.11, 0.06, 0.07],
               note="Units: px for lengths/areas (p = 1), rad for angles. Analytic rows check the closed-form sidewall geometry (sd = 0). Crack widths below ~12 px (~5 sigma) are under-resolved; raise the magnification.")
    # ---------------- 4. figures ----------------
    f, ax = plt.subplots(3, 2, figsize=A4); f.suptitle("4. Bias, variation and minimum useful span", fontsize=13, weight="bold")
    for k, c in zip(("disk", "square", "gap"), ("C0", "C1", "C2")):
        R = [r for r in ORIG if r["kind"] == k]; x = [r["true_px"] for r in R]
        ax[0, 0].errorbar(x, [r["bias_pct"] for r in R], yerr=[[r["bias_pct"] - r["ci_lo"] for r in R], [r["ci_hi"] - r["bias_pct"] for r in R]], fmt="o-", color=c, capsize=3, label=k)
        ax[0, 1].plot(x, [r["rmse"] for r in R], "o-", color=c, label=k)
    for a_ in ax[0]:
        a_.set_xscale("log"); a_.set_xlabel("feature span [px]"); a_.axvline(60, ls=":", c="k"); a_.legend(fontsize=7)
        a_.set_xticks([30, 60, 120, 240]); a_.set_xticklabels(["30", "60", "120", "240"]); a_.minorticks_off()
    ax[0, 0].axhline(0, c="k", lw=0.6); ax[0, 0].set_ylabel("bias % (95 % CI)"); ax[0, 0].set_title("Original methods: bias", fontsize=9)
    ax[0, 1].set_yscale("log"); ax[0, 1].set_ylabel("RMSE % (single measurement)"); ax[0, 1].axhline(3, c="r", ls="--", lw=0.8); ax[0, 1].text(32, 3.3, "3 % tolerance", color="r", fontsize=7); ax[0, 1].set_title("Original methods: RMSE", fontsize=9)
    for lab, c in (("self-estimated", "C3"), ("known", "C4")):
        R = [r for r in EXT if r["quantity"] == "crack width" and lab in r["method"]]; x = [r["width"] for r in R]
        ax[1, 0].errorbar(x, [r["bias_pct"] for r in R], yerr=[[r["bias_pct"] - r["ci_lo"] for r in R], [r["ci_hi"] - r["bias_pct"] for r in R]], fmt="o-", color=c, capsize=3, label="sigma " + lab)
        ax[1, 1].plot(x, [r["rmse"] for r in R], "o-", color=c, label="sigma " + lab)
    for a_ in ax[1]: a_.set_xscale("log", base=2); a_.set_xlabel("crack width [px] (blur sigma = 2.5 px)"); a_.axvline(12, ls=":", c="k"); a_.legend(fontsize=7)
    ax[1, 0].axhline(0, c="k", lw=0.6); ax[1, 0].set_ylabel("bias % (95 % CI)"); ax[1, 0].set_title("Crack width (blurred-box fit)", fontsize=9); ax[1, 0].set_ylim(-120, 120)
    ax[1, 1].set_yscale("log"); ax[1, 1].axhline(3, c="r", ls="--", lw=0.8); ax[1, 1].set_ylabel("RMSE %"); ax[1, 1].set_title("Crack width: RMSE", fontsize=9)
    R = [r for r in EXT if r["method"].startswith("line_angle")]; Q = [r for r in EXT if "eq_diameter" in r["quantity"]]
    ax[2, 0].errorbar([r["tilt"] for r in R], [r["bias_pct"] for r in R], yerr=[[r["bias_pct"] - r["ci_lo"] for r in R], [r["ci_hi"] - r["bias_pct"] for r in R]], fmt="s-", capsize=3, label="in-plane angle")
    ax[2, 0].errorbar([r["tilt"] for r in Q], [r["bias_pct"] for r in Q], yerr=[[r["bias_pct"] - r["ci_lo"] for r in Q], [r["ci_hi"] - r["bias_pct"] for r in Q]], fmt="o-", capsize=3, label="eq. diameter")
    ax[2, 0].axhline(0, c="k", lw=0.6); ax[2, 0].set_xlabel("stage tilt [rad] (corrected)"); ax[2, 0].set_ylabel("bias % (95 % CI)"); ax[2, 0].legend(fontsize=7); ax[2, 0].set_title("Tilt-corrected angle and size", fontsize=9)
    R = [r for r in EXT if "quality sweep" in r["method"]]; lab = [f"s={r['blur']}\nn={r['noise']}" for r in R]
    ax[2, 1].bar(range(len(R)), [r["rmse"] for r in R], color="C5"); ax[2, 1].set_xticks(range(len(R))); ax[2, 1].set_xticklabels(lab, fontsize=7)
    ax[2, 1].set_ylabel("RMSE % (120 px disk)"); ax[2, 1].set_title("Image quality: blur sigma [px], noise", fontsize=9)
    f.tight_layout(rect=[0, 0, 1, 0.96]); pdf.savefig(f); plt.close(f)
    # ---------------- 5. uncertainty budget ----------------
    u_rep = 0.01 / 22.77 * 100; u_meth = 0.1 / math.sqrt(3); u_pix = 0.5 / 147 / math.sqrt(3) * 100 * 0  # pixel quantisation absorbed by sub-pixel fit
    u_scale = 1.0 / math.sqrt(3); u_charge = 0.5
    comps = [("repeatability (3 crops, 50 profiles each)", u_rep, "A", "sd of the mean"),
             ("method bias at 147 px (synthetic, < 0.1 %)", u_meth, "B", "rectangular +-0.1 %"),
             ("scale: hfw / mag calibration (assumed +-1 %)", u_scale, "B", "rectangular +-1 %, not verified"),
             ("charging / beam drift on the fast axis (assumed)", u_charge, "B", "estimate; slow axis rejected")]
    uc = math.sqrt(sum(c[1] ** 2 for c in comps)); U = 2 * uc
    rows = [[c[0], c[2], f"{c[1]:.3f}", c[3]] for c in comps] + [["combined standard uncertainty u_c", "", f"{uc:.3f}", "root sum of squares"], ["expanded uncertainty U (k = 2, ~95 %)", "", f"{U:.2f}", f"22.77 um +- {22.77 * U / 100:.2f} um"]]
    page_table(pdf, "5. Uncertainty budget - unetched film side length (accepted 22.77 um)", ["component", "type", "u [%]", "model"], rows, fs=8.5,
               col_w=[0.42, 0.08, 0.1, 0.36],
               note=f"GUM-style budget. Result: 22.77 um +- {22.77 * U / 100:.2f} um (k = 2). The 3 % challenge tolerance (+-0.68 um) is {3 / U:.1f}x the expanded uncertainty, consistent with acceptance. The budget is dominated by the assumed scale and charging terms, not by the measurement method: calibrating hfw against a known pitch would be the most effective improvement. The slow-axis (vertical) estimate was rejected because charging stripes made it scatter from 7 to 25.6 um.")
    # ---------------- 6. instrument results ----------------
    f = plt.figure(figsize=A4); f.text(0.05, 0.965, "6. Instrument results (practice challenges, 0 points)", fontsize=13, weight="bold", va="top")
    rows = [["try-hunt-particle-find", "locate, 2 um", "solved (2nd try)", "particle at (5.19e-4, -3.81e-4) m, d ~ 5.6 um; 1st try rejected 'not sharp' -> new focus metric"],
            ["try-hunt-patch-unetched", "measure, 3 %", "solved (1st try)", "side 22.77 um, u_rep 0.01 um; fast-axis profiles, first-exposure frame"],
            ["try-hunt-particle-size", "measure, 4 %", "not solved", "measured debris (eq. d 2.93 um), not the target: a detection failure"],
            ["try-hunt-track-short", "locate, 0.6 um", "abandoned", "M3 band identified by wire pitch; bridge detector not finished"]]
    ax = f.add_axes([0.03, 0.78, 0.94, 0.16]); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=["challenge", "type / tol.", "outcome", "measurement / note"], loc="upper center", cellLoc="left", colWidths=[0.2, 0.12, 0.13, 0.55])
    t.auto_set_font_size(False); t.set_fontsize(6.8); t.scale(1, 1.5)
    ims = [("unetched_un_a.png", "Unetched square, 800x, first exposure (measured)"), ("unetched_charged_footprint.png", "Same area after re-scans: charging footprint"),
           ("pf_sub3.png", "Located particle (accepted), focus-corrected"), ("try-hunt-particle-size_meas.png", "Rejected candidate: irregular debris")]
    for i, (fn, cap) in enumerate(ims):
        p = os.path.join(IMG, fn)
        if not os.path.exists(p): continue
        a_ = f.add_axes([0.05 + 0.47 * (i % 2), 0.43 - 0.33 * (i // 2), 0.43, 0.3]); a_.imshow(plt.imread(p), cmap="gray"); a_.set_title(cap, fontsize=8); a_.axis("off")
    pdf.savefig(f); plt.close(f)
    # ---------------- 7. limits ----------------
    page_text(pdf, "7. Limits and recommendations", [
        "## What the statistics cover",
        f"Random error from shot-like noise, scan-line dashes and sub-pixel position (n = {N} seeds per case), plus systematic method bias against exact synthetic truth. The CIs are for the mean bias. The sd and RMSE describe a single measurement.",
        "## What they do not cover",
        "(a) Scale calibration: any hfw or magnification error is a 1:1 relative error in every length. (b) Real edge contrast: SE edge brightening, shadowing and material contrast can move the 50 % point. (c) Charging: it distorts the slow-scan axis (seen on the metalens), so use fast-axis profiles and first-exposure frames. (d) Drift, astigmatism and non-Gaussian probe tails. (e) 3D topography beyond the idealised sidewall models. (f) The small n: the CIs are wide for small features.",
        "## Operating rules derived from the analysis",
        "1. Choose the magnification so the feature spans at least 60 px for diameters, 30 px for side or gap widths, and 12 px (about 5 sigma) for line widths. 2. Focus with the band-pass metric at the measuring magnification, waiting at least one frame time after each change. 3. Measure at tilt 0, or pass the tilt; for heights or sidewalls use the tilted formulas. 4. Read hfw from the same frame. 5. On charging samples, measure the first exposure along the fast axis. 6. Report the value with u = sd / sqrt(n) from the profiles and an expanded U that includes scale and charging terms.",
        "## Next steps",
        "Calibrate the scale against a known pitch (the ASIC wire pitch or the MEMS etch-hole pitch) to remove the dominant budget term. Increase n to 30 for tighter CIs. Add a drift and astigmatism model to the synthetic study. Validate shape_descriptors on the remaining particle-size and gap-particle challenges.",
    ])
print("wrote", os.path.join(RES, "metrology_report.pdf"))
