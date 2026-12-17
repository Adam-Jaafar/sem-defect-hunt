import json, textwrap, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
S=json.load(open("/tmp/all9.json")); OUT="/mnt/session/outputs/method_per_case_report.pdf"; A4=(8.27,11.69)
M=["otsu_area","halfmax_area","radial_erf","feret_mean","outer_circle","outer_ellipse","hough","ransac_ellipse"]
REC={"try-hunt-patch-unetched":"square_side","try-hunt-cone-angle":"(none yet)","try-hunt-gap-particle":"outer_circle"}
def text(pdf,title,paras,fs=9.2):
    f=plt.figure(figsize=A4); f.text(0.07,0.955,title,fontsize=15,weight="bold",va="top"); y=0.915
    for q in paras:
        if q.startswith("##"): y-=0.01; f.text(0.07,y,q[2:].strip(),fontsize=11.5,weight="bold",va="top"); y-=0.027; continue
        for i,l in enumerate(textwrap.wrap(q,104) or [""]): f.text(0.085 if (q.startswith("- ") and i) else 0.07,y,l,fontsize=fs,va="top"); y-=0.0172
        y-=0.006
    pdf.savefig(f); plt.close(f)
with PdfPages(OUT) as pdf:
    text(pdf,"Best measurement method per practice case",[
        "Eight sizing/centring methods were applied to the saved real frames of the nine Virtual SEM practice cases. Each was scored against the accepted practice result.",
        "## Methods",
        "otsu_area, halfmax_area (equivalent-area diameter of a threshold mask); radial_erf (radial erf edges); feret_mean (mean caliper width); outer_circle / outer_ellipse (outer falling edge per ray + robust fit); hough (Hough circle); ransac_ellipse (Canny + RANSAC ellipse).",
        "Dark targets (crack, etched square, wire break) were inverted first. Every method used the same crop around the detected target.",
        "## Score",
        "Score = error / tolerance of the case (< 1 = within tolerance).",
        "- Locate cases: distance between the method's centre and the accepted position (frame centre at the accepted submission).",
        "- Measure cases: relative size error against the accepted value (particle 9.976 um; unetched side 22.77 um, compared as sqrt(area)).",
        "## Summary",
        "- Round particles (particle-find, particle-size, gap-particle): outer_circle. It is unaffected by the bright SE rim; Otsu is off by 14x tolerance on particle-size.",
        "- Dark squares and blobs (patch-etched, track-short): halfmax_area; circle fits fail on squares.",
        "- Thin dark gaps (track-crack): radial_erf. Dark elongated crack (pad-crack): otsu_area centroid.",
        "- Square side length (patch-unetched): none of the 8 passes; square_side (fast-axis erf profiles) is required. It gave the accepted 22.77 um.",
        "- cone-angle: no usable frames. The planned method is sidewall_angle_near_wall with h = 0.6 um.",
        "All choices are recorded in code: metrology.CASE_METHOD (method, score, note) and metrology.measure_target(case, im, p, polarity).",
    ])
    f=plt.figure(figsize=A4); f.text(0.05,0.965,"Score per case and method (error / tolerance, green < 1)",fontsize=13,weight="bold",va="top")
    rows=[]; colors=[]
    for s in S:
        name=s["case"].replace("try-hunt-","")+("*" if s["kind"]=="locate*" else "")
        r=[name]+[("%.2f"%s["scores"][m]) if s["scores"] and np.isfinite(s["scores"][m]) else "n/a" for m in M]+[REC.get(s["case"],s["best"]) or "-"]
        rows.append(r); colors.append(["w"]+[("#d9f2d9" if (s["scores"] and np.isfinite(s["scores"][m]) and s["scores"][m]<1) else ("#f7dede" if s["scores"] else "#eeeeee")) for m in M]+["#fff3c4"])
    ax=f.add_axes([0.02,0.45,0.96,0.48]); ax.axis("off")
    t=ax.table(cellText=rows,cellColours=colors,colLabels=["case"]+[m.replace("_","\n") for m in M]+["recorded\nmethod"],loc="upper center",cellLoc="center",colWidths=[0.15]+[0.085]*8+[0.13])
    t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1,2.3)
    f.text(0.05,0.42,"\n".join(textwrap.wrap("* track-short: the reference position is inferred (the case was not accepted). gap-particle: all methods score ~0 on the centred frame, so the case does not discriminate. pad-crack: the reference came from a similar dark-blob midpoint, so otsu_area is favoured.",115)),fontsize=8.5,va="top")
    a=f.add_axes([0.1,0.07,0.85,0.28]); ok=[s for s in S if s["scores"]]
    for j,m in enumerate(M):
        a.scatter([j]*len(ok),[min(s["scores"][m],50) if np.isfinite(s["scores"][m]) else np.nan for s in ok],s=18)
    a.axhline(1,color="r",lw=1); a.set_yscale("log"); a.set_xticks(range(8)); a.set_xticklabels(M,rotation=30,fontsize=7.5); a.set_ylabel("error / tolerance (log)"); a.set_title("All cases per method (capped at 50)",fontsize=9)
    pdf.savefig(f); plt.close(f)
    text(pdf,"Limits and use",[
        "## Limits",
        "- Each case has one frame, except particle-size (three), so the scores show agreement with one accepted result, not a statistical accuracy.",
        "- Locate references equal the frame centre at the accepted submission. The server accepts anything within the tolerance, so the true centre is only known to that tolerance.",
        "- The circle/ellipse methods assume a convex compact object. On squares and elongated defects they are not appropriate.",
        "## How to use in the pipeline",
        "r = metrology.measure_target(case, crop, pixel_size, polarity='dark' or 'bright') -> centre_px, size [m], detail.",
        "Re-centre with dX = -(u-512) p, dY = -(v-384) p. Image the target at >= 60-120 px across after alignment and focus at that magnification.",
        "Files: metrology.py (CASE_METHOD, measure_target, particle_size), all9.py (this evaluation), all9.json (scores).",
    ])
print(OUT)
