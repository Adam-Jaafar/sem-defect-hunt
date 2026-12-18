import json, textwrap, numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
S=json.load(open("/tmp/all9.json")); A={r["case"]:r for r in json.load(open("/tmp/auto_eval.json"))}
OUT="/mnt/session/outputs/method_performance_report.pdf"; A4=(8.27,11.69)
M=["otsu_area","halfmax_area","radial_erf","feret_mean","outer_circle","outer_ellipse","hough","ransac_ellipse","AUTO (geometry)"]
cases=[s for s in S if s["scores"]]
def sc(s,m): return A[s["case"]]["score"] if m.startswith("AUTO") else s["scores"][m]
stats=[]
for m in M:
    v=np.array([sc(s,m) for s in cases],float); ok=np.isfinite(v)
    stats.append(dict(m=m,passed=int(np.sum(v[ok]<1)),n=len(v),median=float(np.nanmedian(v)),mean=float(np.nanmean(np.minimum(v,50))),worst=float(np.nanmax(v)),
                      best_cases=sum(1 for s in cases if np.isfinite(sc(s,m)) and sc(s,m)<=min(sc(s,q) for q in M if np.isfinite(sc(s,q)))+1e-9)))
stats.sort(key=lambda d:(-d["passed"],d["median"]))
GOOD={"otsu_area":"fast; fine for dark compact blobs and thin dark cracks","halfmax_area":"robust centroid for squares/blobs; size biased by edge shape","radial_erf":"good on thin dark gaps; biased inward by bright particle rims",
      "feret_mean":"stable but overestimates (caliper of a noisy outline)","outer_circle":"best for round particles (bright rim immune), 0.02 % repeatability","outer_ellipse":"same as outer_circle, gives axes for oval particles",
      "hough":"centres OK, sizes not repeatable (1.8 %)","ransac_ellipse":"accurate when edges are clean; fails badly on lines/squares (up to 132x)","AUTO (geometry)":"classifies shape (circularity, corners/90 deg, aspect, matchShapes, fitLine) and picks the method"}
with PdfPages(OUT) as pdf:
    f=plt.figure(figsize=A4); f.text(0.06,0.955,"How good is each measurement method?",fontsize=16,weight="bold",va="top")
    para=["Data: saved real frames of 8 Virtual SEM practice cases (cone-angle has none). Score = error / tolerance against the accepted practice result (< 1 = within tolerance). Locate cases: centre error. Measure cases: size error (particle 9.976 um, unetched side 22.77 um).",
          "Result: the geometry-based AUTO selection passes 8/8 cases. The best single methods, halfmax_area and feret_mean, pass 6/8; outer_circle passes 4/8 but is the most accurate on round particles. Methods that assume a circle fail on squares and lines; threshold methods fail on bright particle rims."]
    y=0.91
    for q in para:
        for l in textwrap.wrap(q,108): f.text(0.06,y,l,fontsize=9,va="top"); y-=0.017
        y-=0.008
    rows=[[d["m"],f"{d['passed']}/{d['n']}",f"{d['median']:.2f}",f"{d['mean']:.2f}",f"{d['worst']:.1f}",str(d["best_cases"]),"\n".join(textwrap.wrap(GOOD[d["m"]],42))] for d in stats]
    ax=f.add_axes([0.03,0.25,0.94,0.56]); ax.axis("off")
    t=ax.table(cellText=rows,colLabels=["method","passed","median","mean*","worst","best in","strength / weakness"],loc="upper center",cellLoc="center",colWidths=[0.17,0.07,0.08,0.08,0.08,0.07,0.45])
    t.auto_set_font_size(False); t.set_fontsize(7.4); t.scale(1,2.6)
    for (i,j),c in t.get_celld().items():
        if i==0: c.set_facecolor("#dde5ee"); c.set_text_props(weight="bold")
        elif rows[i-1][0].startswith("AUTO"): c.set_facecolor("#d9f2d9")
    f.text(0.06,0.22,"\n".join(textwrap.wrap("Ranked by cases passed, then median score. * mean with scores capped at 50. 'best in' = number of cases where the method had the lowest score (ties counted). Gap-particle is ~0 for all methods (centred frame) and does not discriminate; pad-crack favours otsu_area because its reference came from a similar dark-blob midpoint; track-short reference is inferred.",120)),fontsize=8,va="top")
    pdf.savefig(f); plt.close(f)
    f=plt.figure(figsize=A4); f.text(0.05,0.965,"Score per case and method (green < 1)",fontsize=13,weight="bold",va="top")
    rows=[]; col=[]
    for s in cases:
        r=[s["case"].replace("try-hunt-","")]; c=["w"]
        for m in M:
            v=sc(s,m); r.append("n/a" if not np.isfinite(v) else (f"{v:.2f}" if v<100 else f"{v:.0f}")); c.append("#eeeeee" if not np.isfinite(v) else ("#d9f2d9" if v<1 else "#f7dede"))
        rows.append(r); col.append(c)
    ax=f.add_axes([0.02,0.55,0.96,0.38]); ax.axis("off")
    t=ax.table(cellText=rows,cellColours=col,colLabels=["case"]+[m.replace("_","\n").replace(" (","\n(") for m in M],loc="upper center",cellLoc="center",colWidths=[0.15]+[0.094]*9)
    t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1,2.2)
    a=f.add_axes([0.1,0.08,0.85,0.4]); data=[[min(sc(s,m),200) for s in cases if np.isfinite(sc(s,m))] for m in M]
    a.boxplot(data,whis=(0,100)); a.set_yscale("log"); a.axhline(1,color="r",lw=1)
    a.set_xticks(range(1,len(M)+1)); a.set_xticklabels([m.replace(" (geometry)","") for m in M],rotation=30,fontsize=7.5); a.set_ylabel("error / tolerance (log, capped 200)")
    a.set_title("Spread of scores over the 8 cases (red line = tolerance)",fontsize=9)
    pdf.savefig(f); plt.close(f)
    f=plt.figure(figsize=A4); f.text(0.06,0.955,"Per-method notes and recommendations",fontsize=14,weight="bold",va="top"); y=0.91
    notes=[("Particle size (real frames, accepted 9.976 um)","outer_circle 9.971 um (-0.05 %, sd 0.02 %); outer_ellipse -0.08 %; halfmax +0.68 %; hough +0.44 % (sd 1.8 %); ransac +0.79 %; feret +1.50 %; radial_erf -8.6 %; otsu -57 % (segments only the bright rim)."),
           ("Squares (patch cases)","Circle/ellipse fits are 2-9x tolerance. AUTO detects 4 corners near 90 deg and uses rotated-rectangle erf side profiles: unetched side 22.69 um (score 0.11; none of the 8 passed), etched centre 0.03. Caveat: the second side length was wrong (charging on unetched; crop on etched), so rectangle sizes need verification."),
           ("Lines / cracks","AUTO classifies the pad crack as a line (aspect 12) and uses fitLine + blurred-box width: 22.0 um x 1.15 um, score 0.04. Circle fits are 11x tolerance; radial_erf fails on the long crack but is the best fixed method on the short wire break."),
           ("Wire break / bridge (ASIC)","Both fall to 'irregular' in AUTO (halfmax centroid): 0.19 and 0.38, within tolerance. A dedicated wire-gap / wire-bridge detector (gap rows between wires) is the next improvement."),
           ("Recommendation","Use metrology.measure_target(..., auto=True) (AUTO) by default. Report size with the method's uncertainty. Image targets at >= 60-120 px. Treat rectangle second-side values with care on charging samples (fast-axis only).")]
    for h,q in notes:
        f.text(0.06,y,h,fontsize=11,weight="bold",va="top"); y-=0.026
        for l in textwrap.wrap(q,108): f.text(0.06,y,l,fontsize=9,va="top"); y-=0.017
        y-=0.015
    f.text(0.06,y-0.01,"\n".join(textwrap.wrap("Limits: one frame per case (three for particle-size); locate references equal the accepted frame centre (true position known only within tolerance); six of the eight scores test centre-finding, only particle-size and patch-unetched test size.",110)),fontsize=8.5,va="top")
    pdf.savefig(f); plt.close(f)
for d in stats: print(d["m"],d["passed"],round(d["median"],2))
print(OUT)
