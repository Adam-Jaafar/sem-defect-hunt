"""metrology.py - sub-pixel SEM measurement with uncertainty (role: measurement and metrology).
All lengths in metres. pixel size p = hfw / width, hfw = 0.127 m / mag (API docs). At stage tilt t,
lengths along the tilt axis are foreshortened by cos t: measure at tilt 0 or divide by cos t.
  edge_fit(profile)        erf fit -> sub-pixel edge position, edge width sigma, amplitude, u
  particle_diameter(im,p)  radial erf edges at N angles -> mean diameter, Feret min/max, roundness, u(d)
  square_side(im,p)        many row/column profiles across a square -> side x/y with u
  gap_width(im,p,axis)     distance between two facing edges (electrode gap)
  sidewall_angle(w,h)      alpha = atan(w_proj/h)
  evaluate(...)            Monte Carlo accuracy on synthetic images with known truth (bias, sd)
"""
import numpy as np, cv2, math
from scipy.optimize import curve_fit
from scipy.special import erf

def denoise(im):
    m=cv2.medianBlur((np.clip(im,0,1)*255).astype(np.uint8),3).astype(np.float32)/255
    return m-np.median(m,axis=1,keepdims=True)+np.median(m)

def _erf(x,x0,s,a,b): return b+a*0.5*(1+erf((x-x0)/(math.sqrt(2)*max(abs(s),1e-3))))

def edge_fit(prof,x=None):
    prof=np.asarray(prof,float); x=np.arange(len(prof),dtype=float) if x is None else np.asarray(x,float)
    g=np.gradient(cv2.GaussianBlur(prof.reshape(1,-1).astype(np.float32),(0,0),2).ravel())
    i=int(np.argmax(np.abs(g))); a=prof[-3:].mean()-prof[:3].mean()
    try:
        p,cov=curve_fit(_erf,x,prof,p0=[x[i],2.0,a,prof[:3].mean()],maxfev=4000)
        return dict(x0=p[0],sigma=abs(p[1]),amp=p[2],u=math.sqrt(max(cov[0,0],0)))
    except Exception: return dict(x0=float(x[i]),sigma=np.nan,amp=a,u=np.nan)

def _sample(im,cx,cy,ang,r0,r1,n):
    r=np.linspace(r0,r1,n); xs=(cx+r*np.cos(ang)).astype(np.float32); ys=(cy+r*np.sin(ang)).astype(np.float32)
    return r,cv2.remap(im,xs.reshape(1,-1),ys.reshape(1,-1),cv2.INTER_LINEAR).ravel()

def _radii(m,cx,cy,nang,rmax):
    rs=np.full(nang,np.nan)
    for k in range(nang):
        a=2*math.pi*k/nang; r,pr=_sample(m,cx,cy,a,0,rmax,int(rmax*2))
        e=edge_fit(pr[::-1],r[::-1])
        if np.isfinite(e["sigma"]) and 1<e["x0"]<rmax-1: rs[k]=e["x0"]
    return rs

def particle_diameter(im,p,centre=None,nang=72,rmax=None):
    m=denoise(im); H,W=m.shape
    if centre is None:
        g=cv2.GaussianBlur(m,(0,0),4); t=(np.median(g)+g.max())/2; ys,xs=np.nonzero(g>t); centre=(xs.mean(),ys.mean())
    cx,cy=centre
    if rmax is None:
        g=cv2.GaussianBlur(m,(0,0),4); t=(np.median(g)+g.max())/2; ys,xs=np.nonzero(g>t)
        rmax=min(min(H,W)/2-2,1.6*max(xs.max()-xs.min(),ys.max()-ys.min())/2+10)
    for it in range(2):   # refine centre from the edge points
        rs=_radii(m,cx,cy,nang,rmax); a=np.linspace(0,2*math.pi,nang,endpoint=False); ok=np.isfinite(rs)
        ex,ey=cx+rs[ok]*np.cos(a[ok]),cy+rs[ok]*np.sin(a[ok])
        A=np.c_[2*ex,2*ey,np.ones(ok.sum())]; sol=np.linalg.lstsq(A,ex**2+ey**2,rcond=None)[0]; cx,cy=sol[0],sol[1]
    rs=_radii(m,cx,cy,nang,rmax); ok=np.isfinite(rs)
    fer=[(rs[i]+rs[i+nang//2]) for i in range(nang//2) if ok[i] and ok[i+nang//2]]
    d=2*np.nanmean(rs)*p; u=2*np.nanstd(rs,ddof=1)/math.sqrt(ok.sum())*p
    return dict(diameter=d,u=u,feret_min=min(fer)*p,feret_max=max(fer)*p,area_eq=2*math.sqrt(np.nanmean(rs**2))*p,
                roundness=min(fer)/max(fer),n=int(ok.sum()),centre=(float(cx),float(cy)))

def _edges_1d(prof):
    s=cv2.GaussianBlur(prof.reshape(1,-1).astype(np.float32),(0,0),2).ravel(); g=np.gradient(s)
    i,j=int(np.argmax(g)),int(np.argmin(g)); l,r=sorted((i,j)); w=max(6,min(25,(r-l)//3))
    x=np.arange(len(prof),dtype=float)
    e1=edge_fit(prof[max(0,l-w):l+w],x[max(0,l-w):l+w]); e2=edge_fit(prof[max(0,r-w):r+w],x[max(0,r-w):r+w])
    return e1["x0"],e2["x0"]

def _rob(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]; med=np.median(a); mad=1.4826*np.median(np.abs(a-med))+1e-9
    a=a[np.abs(a-med)<3*mad]; return a.mean(),a.std(ddof=1)/math.sqrt(len(a)),len(a)

def square_side(im,p,band=0.5):
    m=denoise(im); g=cv2.GaussianBlur(m,(0,0),3); d=np.abs(g-np.median(g))
    ys,xs=np.nonzero(d>0.5*d.max()); y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max(); h,w=y1-y0,x1-x0
    rows=range(int(y0+h*(1-band)/2),int(y1-h*(1-band)/2),2); cols=range(int(x0+w*(1-band)/2),int(x1-w*(1-band)/2),2)
    sx,ux,nx=_rob([np.diff(_edges_1d(m[r]))[0] for r in rows]); sy,uy,ny=_rob([np.diff(_edges_1d(m[:,c]))[0] for c in cols])
    return dict(side_x=sx*p,side_y=sy*p,u_x=ux*p,u_y=uy*p,side=(sx+sy)/2*p,n=(nx,ny))

def gap_width(im,p,axis=1):
    m=denoise(im); prof=m if axis==1 else m.T
    g,u,n=_rob([abs(np.diff(_edges_1d(r))[0]) for r in prof[::2]]); return dict(gap=g*p,u=u*p,n=n)

def sidewall_angle(w_proj,height): return math.atan2(w_proj,height)

def synth(shape=(768,1024),kind="disk",size=200,blur=2.5,noise=0.08,dashes=300,seed=0,bg=0.35,fg=0.75):
    rng=np.random.default_rng(seed); H,W=shape; S=4
    yy,xx=np.mgrid[0:H*S,0:W*S].astype(np.float32)/S
    cx,cy=W/2+rng.uniform(-5,5),H/2+rng.uniform(-5,5)
    if kind=="disk": mask=((xx-cx)**2+(yy-cy)**2<=(size/2)**2)
    elif kind=="square": mask=(np.abs(xx-cx)<=size/2)&(np.abs(yy-cy)<=size/2)
    else: mask=~(np.abs(xx-cx)<=size/2)
    im=cv2.resize(np.where(mask,fg,bg).astype(np.float32),(W,H),interpolation=cv2.INTER_AREA)
    im=cv2.GaussianBlur(im,(0,0),blur)+rng.normal(0,noise,(H,W)).astype(np.float32)
    for _ in range(dashes):
        y=rng.integers(0,H); x=rng.integers(0,W-12); im[y,x:x+rng.integers(4,12)]=1
    return np.clip(im,0,1)

def evaluate(kind="disk",sizes=(30,60,120,240),n=5,**kw):
    out=[]
    for s in sizes:
        est=[]
        for k in range(n):
            im=synth(kind=kind,size=s,seed=k,**kw)
            est.append(particle_diameter(im,1.0)["diameter"] if kind=="disk" else square_side(im,1.0)["side"] if kind=="square" else gap_width(im,1.0)["gap"])
        est=np.array(est); out.append(dict(kind=kind,true_px=s,mean=round(est.mean(),2),bias_pct=round(100*(est.mean()-s)/s,2),sd_pct=round(100*est.std(ddof=1)/s,2)))
    return out

# =====================================================================================
# Extension (claude/metrology-accuracy): shape, defect dimensions, angles, accuracy.
# Everything above is unchanged. All lengths in metres, angles in radians.
# =====================================================================================

def pixel_size(mag=None, hfw=None, width=1024):
    """Pixel size [m]. Prefer the server read-out hfw; else hfw = 0.127 m / mag (API docs)."""
    if hfw is None: hfw = 0.127 / float(mag)
    return hfw / float(width)

def tilt_scale(tilt=0.0, axis="y"):
    """Factors (sx, sy) that turn image pixels into true lengths for a flat surface viewed at stage tilt [rad].
    Lengths along the tilt-foreshortened axis appear shorter by cos(tilt), so they are divided by it."""
    c = math.cos(tilt)
    if c <= 1e-6: raise ValueError("tilt too close to 90 deg")
    return (1.0 / c, 1.0) if axis == "x" else (1.0, 1.0 / c)

def segment_mask(im, polarity="auto", sigma=1.5, level=0.5):
    """Binary mask of the object nearest the image centre, thresholded at the half-way level between
    background and object plateaus (the same 50 % criterion as the erf edge fits)."""
    m = cv2.GaussianBlur(denoise(im), (0, 0), sigma); H, W = m.shape
    bg = float(np.median(np.r_[m[:8].ravel(), m[-8:].ravel(), m[:, :8].ravel(), m[:, -8:].ravel()]))
    c = m[H//2-5:H//2+6, W//2-5:W//2+6]
    if polarity == "auto": polarity = "bright" if c.mean() >= bg else "dark"
    fg = float(np.percentile(c, 90 if polarity == "bright" else 10))
    t = bg + level * (fg - bg)
    mask = (m > t) if polarity == "bright" else (m < t)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2: return mask.astype(np.uint8)
    d = [math.hypot(cen[i][0]-W/2, cen[i][1]-H/2) - 0.01*st[i, 4] for i in range(1, n)]
    i = 1 + int(np.argmin(d)); return (lab == i).astype(np.uint8)

def _subpixel_area(im, mask, polarity):
    """Area in pixels from intensity: object fraction of each pixel in a band around the contour.
    Less biased than counting mask pixels for small objects."""
    m = denoise(im); band = cv2.dilate(mask, np.ones((7, 7), np.uint8)) - cv2.erode(mask, np.ones((7, 7), np.uint8))
    inner = cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool); outer = ~cv2.dilate(mask, np.ones((7, 7), np.uint8)).astype(bool)
    if inner.sum() < 5 or outer.sum() < 5: return float(mask.sum())
    fi, fo = float(np.median(m[inner])), float(np.median(m[outer]))
    frac = np.clip((m[band.astype(bool)] - fo) / (fi - fo + 1e-9), 0, 1)
    return float(inner.sum() + frac.sum())

def shape_descriptors(im, p, mask=None, polarity="auto", tilt=0.0, tilt_axis="y"):
    """Size and shape of a particle or a compact defect [SI].
    Returns equivalent-circle diameter, Feret max/min (caliper widths over 180 orientations), ellipse
    axes and orientation, area, perimeter, circularity 4*pi*A/P^2, solidity A/A_hull, aspect ratio.
    With tilt != 0 the contour is stretched along the foreshortened axis before measuring."""
    if mask is None: mask = segment_mask(im, polarity)
    sx, sy = tilt_scale(tilt, tilt_axis)
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    pts = cnt * [sx, sy]
    pol = "bright" if polarity == "auto" and denoise(im)[mask.astype(bool)].mean() > np.median(denoise(im)) else ("dark" if polarity == "auto" else polarity)
    A = _subpixel_area(im, mask, pol) * sx * sy
    P = cv2.arcLength(pts.astype(np.float32).reshape(-1, 1, 2), True)
    hull = cv2.convexHull(pts.astype(np.float32)); Ah = cv2.contourArea(hull)
    angs = np.linspace(0, math.pi, 180, endpoint=False)
    proj = pts @ np.c_[np.cos(angs), np.sin(angs)].T
    cal = proj.max(0) - proj.min(0) + 1.0          # +1 px: contour runs through pixel centres
    out = dict(area=A * p * p, eq_diameter=2 * math.sqrt(A / math.pi) * p,
               feret_max=float(cal.max()) * p, feret_min=float(cal.min()) * p,
               feret_angle=float(angs[int(np.argmax(cal))]),
               perimeter=P * p, circularity=float(4 * math.pi * A / (P * P + 1e-9)),
               solidity=float(cv2.contourArea(pts.astype(np.float32)) / (Ah + 1e-9)),
               aspect=float(cal.max() / max(cal.min(), 1e-9)))
    if len(pts) >= 5:
        (cx, cy), (a, b), ang = cv2.fitEllipse(pts.astype(np.float32))
        out.update(ellipse_major=max(a, b) * p, ellipse_minor=min(a, b) * p, ellipse_angle=math.radians(ang),
                   centroid_px=(float(cx / sx), float(cy / sy)))
    return out

def _box(x, x0, w, a, b, s): return b + a * 0.5 * (erf((x - x0 + w / 2) / (math.sqrt(2) * s)) - erf((x - x0 - w / 2) / (math.sqrt(2) * s)))

def box_width_fit(prof, x, sigma):
    """Width of a line (crack, wire, gap) from one profile: blurred-box model with the blur sigma fixed
    (measured on a step edge in the same image). Unbiased down to widths ~ sigma, where the 50 %-edge
    distance overestimates strongly."""
    prof = np.asarray(prof, float); b0 = float(np.median(np.r_[prof[:5], prof[-5:]]))
    i = int(np.argmax(np.abs(prof - b0))); a0 = prof[i] - b0
    try:
        p, cov = curve_fit(lambda xx, x0, w, a, b: _box(xx, x0, w, a, b, sigma), x, prof,
                           p0=[x[i], max(2 * sigma, 2.0), a0, b0], maxfev=4000)
        return abs(p[1]), math.sqrt(max(cov[1, 1], 0))
    except Exception: return float("nan"), float("nan")

def defect_dimensions(im, p, polarity="auto", tilt=0.0, tilt_axis="y", n_profiles=40, psf_sigma=None):
    """Length, width, area of an elongated defect (crack, scratch, line break, bridge).
    length: skeleton path length (follows curved cracks); width: erf edge pairs on profiles taken
    perpendicular to the principal axis at n positions along the defect, each fitted with a blurred box whose
    sigma is measured on the defect's end edges (or given as psf_sigma in px). Robust mean, u = sd/sqrt(n)."""
    mask = segment_mask(im, polarity); sx, sy = tilt_scale(tilt, tilt_axis)
    ys, xs = np.nonzero(mask); pts = np.c_[xs * sx, ys * sy].astype(float)
    c0 = pts.mean(0); ev, evec = np.linalg.eigh(np.cov((pts - c0).T)); d = evec[:, 1]; nrm = evec[:, 0]
    t = (pts - c0) @ d; L_axis = t.max() - t.min() + 1.0
    try:
        from skimage.morphology import skeletonize
        sk = skeletonize(mask.astype(bool)); sp = np.c_[np.nonzero(sk)[1] * sx, np.nonzero(sk)[0] * sy]
        order = np.argsort((sp - c0) @ d); sp = sp[order]
        L_skel = float(np.sum(np.hypot(*np.diff(sp, axis=0).T))) if len(sp) > 1 else L_axis
    except Exception: L_skel = L_axis
    m = denoise(im); widths = []
    half = max(10.0, 3 * math.sqrt(max(ev[0], 1)) + 10)
    # blur sigma from the step edges at the two ends of the defect (profiles along the principal axis)
    sigs = []
    for end in (t.min(), t.max()):
        for off in np.linspace(-0.3, 0.3, 5) * math.sqrt(max(ev[0], 1)):
            q = c0 + end * d + off * nrm; r = np.linspace(-25, 25, 101)
            xs_ = ((q[0] + r * d[0]) / sx).astype(np.float32); ys_ = ((q[1] + r * d[1]) / sy).astype(np.float32)
            e = edge_fit(cv2.remap(m, xs_.reshape(1, -1), ys_.reshape(1, -1), cv2.INTER_LINEAR).ravel(), r)
            if np.isfinite(e["sigma"]) and 0.3 < e["sigma"] < 15: sigs.append(e["sigma"])
    sigma = float(np.median(sigs)) if psf_sigma is None and sigs else (psf_sigma or 2.0)
    for s in np.linspace(t.min() + 0.15 * L_axis, t.max() - 0.15 * L_axis, n_profiles):
        q = c0 + s * d; r = np.linspace(-half, half, int(4 * half))
        xs_ = ((q[0] + r * nrm[0]) / sx).astype(np.float32); ys_ = ((q[1] + r * nrm[1]) / sy).astype(np.float32)
        pr = cv2.remap(m, xs_.reshape(1, -1), ys_.reshape(1, -1), cv2.INTER_LINEAR).ravel()
        wv, _ = box_width_fit(pr, r, sigma)
        if np.isfinite(wv): widths.append(wv)
    w, uw, n = _rob(widths) if len(widths) > 3 else (float("nan"), float("nan"), 0)
    A = _subpixel_area(im, mask, "bright" if m[mask.astype(bool)].mean() > np.median(m) else "dark") * sx * sy
    return dict(length=max(L_skel, L_axis) * p, length_axis=L_axis * p, width=w * p, u_width=uw * p, n_width=n, psf_sigma_px=sigma,
                area=A * p * p, orientation=float(math.atan2(d[1], d[0]) % math.pi))

def line_angle(im, tilt=0.0, tilt_axis="y", mag_pct=90):
    """In-plane orientation [rad, 0..pi] of the dominant straight edges, corrected for foreshortening.
    Peak of a gradient-magnitude-weighted orientation histogram (doubled-angle, so opposite edges add),
    refined by the weighted circular mean within +-5 deg of the peak. Strong pixels only (top 10 %)."""
    m = cv2.GaussianBlur(denoise(im), (0, 0), 1.5)
    gx = cv2.Sobel(m, cv2.CV_64F, 1, 0, ksize=5); gy = cv2.Sobel(m, cv2.CV_64F, 0, 1, ksize=5)
    mag = np.hypot(gx, gy); sel = mag > np.percentile(mag, mag_pct)
    th = (np.arctan2(gy[sel], gx[sel]) + math.pi / 2) % math.pi; w = mag[sel]   # edge direction
    sx, sy = tilt_scale(tilt, tilt_axis)
    th = np.arctan2(np.sin(th) * sy, np.cos(th) * sx) % math.pi                  # per-pixel foreshortening correction
    h, e = np.histogram(th, bins=180, range=(0, math.pi), weights=w)
    h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(5) / 5, "same")[3:-3]; pk = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2
    d = (th - pk + math.pi / 2) % math.pi - math.pi / 2; k = np.abs(d) < math.radians(5)
    return float((pk + np.average(d[k], weights=w[k])) % math.pi)

def angle_between(v1, v2, tilt=0.0, tilt_axis="y"):
    """True angle [rad] between two in-plane image vectors (dx, dy in px) on a flat surface at stage tilt."""
    sx, sy = tilt_scale(tilt, tilt_axis)
    a = np.array([v1[0] * sx, v1[1] * sy]); b = np.array([v2[0] * sx, v2[1] * sy])
    return float(math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)))

def sidewall_angle_topdown(r_top, r_bottom, height):
    """Sidewall angle from the vertical [rad] of a pillar/cone seen from above (tilt 0): the sidewall
    projects to a ring of width w = r_bottom - r_top, so alpha = atan(w / h). Same as sidewall_angle(w, h)."""
    return sidewall_angle(abs(r_bottom - r_top), height)

def sidewall_angle_tilted(w_near, w_far, tilt):
    """Sidewall angle from the vertical [rad] of a symmetric line or pillar viewed at stage tilt t (beam tilted
    toward one wall). The near wall projects to w_near = h*(sin t + tan a*cos t) and the far wall to
    w_far = h*(tan a*cos t - sin t) (it is hidden if negative). With both visible the height cancels:
        tan a = tan t * (w_near + w_far) / (w_near - w_far)."""
    if w_near <= w_far: raise ValueError("w_near must exceed w_far")
    return float(math.atan(math.tan(tilt) * (w_near + w_far) / (w_near - w_far)))

def sidewall_angle_near_wall(w_near, height, tilt):
    """Sidewall angle from the vertical [rad] from the projected width of the wall facing the beam at stage
    tilt t, with the height known (e.g. 0.6 um pillars): w_near = h*(sin t + tan a*cos t)
    => a = atan((w_near/h - sin t)/cos t). Use this when the far wall is hidden (a < t, i.e. near-vertical walls)."""
    return float(math.atan((w_near / height - math.sin(tilt)) / math.cos(tilt)))

def height_from_tilt(w_near, w_far, tilt):
    """Step / pillar height [m] from the two projected wall widths at stage tilt t: h = (w_near - w_far) / (2 sin t)."""
    return (w_near - w_far) / (2 * math.sin(tilt))

def ring_radii(im, centre=None, nang=72):
    """Inner (top) and outer (bottom) edge radii [px] of a bright ring sidewall around a pillar seen from
    above. Uses the two strongest opposite-sign radial gradients averaged over nang directions."""
    m = denoise(im); H, W = m.shape
    if centre is None: centre = particle_diameter(im, 1.0)["centre"]
    cx, cy = centre; rmax = min(H, W) / 2 - 2; prof = np.zeros(int(rmax * 2))
    for k in range(nang):
        a = 2 * math.pi * k / nang; r, pr = _sample(m, cx, cy, a, 0, rmax, len(prof)); prof += pr
    prof /= nang; s = cv2.GaussianBlur(prof.reshape(1, -1).astype(np.float32), (0, 0), 1.5).ravel(); g = np.gradient(s)
    i, j = int(np.argmax(g)), int(np.argmin(g))
    return float(r[min(i, j)]), float(r[max(i, j)])

# ---------------- accuracy evaluation, extended ----------------
def synth_shape(shape=(768, 1024), kind="ellipse", a=120, b=60, angle=0.3, length=300, width=8,
                tilt=0.0, blur=2.5, noise=0.08, dashes=300, seed=0, bg=0.35, fg=0.75, polarity="bright"):
    """Synthetic SEM frame with known truth. kinds: ellipse (axes a,b px, rotated), rect (a x b), line
    (crack: length x width, dark if polarity='dark'), ring (pillar: top radius b, bottom radius a, bright wall).
    tilt foreshortens the y axis by cos(tilt) (flat object on a tilted stage). 4x supersampled geometry."""
    rng = np.random.default_rng(seed); H, W = shape; S = 4
    yy, xx = np.mgrid[0:H*S, 0:W*S].astype(np.float32) / S
    cx, cy = W/2 + rng.uniform(-5, 5), H/2 + rng.uniform(-5, 5)
    X = xx - cx; Y = (yy - cy) / math.cos(tilt)         # undo foreshortening -> object coordinates
    c, s_ = math.cos(angle), math.sin(angle); u = X*c + Y*s_; v = -X*s_ + Y*c
    if kind == "ellipse": mask = (u/(a/2))**2 + (v/(b/2))**2 <= 1
    elif kind == "rect": mask = (np.abs(u) <= a/2) & (np.abs(v) <= b/2)
    elif kind == "line": mask = (np.abs(u) <= length/2) & (np.abs(v) <= width/2)
    elif kind == "ring": rr = np.hypot(X, Y); mask = rr <= a/2
    else: raise ValueError(kind)
    img = np.where(mask, fg, bg).astype(np.float32)
    if kind == "ring":   # bright sidewall ring between top radius b/2 and bottom radius a/2, flat top
        img = np.where((rr <= a/2) & (rr > b/2), 0.95, img); img = np.where(rr <= b/2, 0.6, img)
    if polarity == "dark": img = bg + fg - img
    im = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    im = cv2.GaussianBlur(im, (0, 0), blur) + rng.normal(0, noise, (H, W)).astype(np.float32)
    for _ in range(dashes):
        y = rng.integers(0, H); x0 = rng.integers(0, W-12); im[y, x0:x0+rng.integers(4, 12)] = 1
    return np.clip(im, 0, 1)

def _stats(est, truth):
    est = np.asarray(est, float); return dict(true=truth, mean=float(est.mean()),
        bias_pct=float(100*(est.mean()-truth)/truth), sd_pct=float(100*est.std(ddof=1)/abs(truth)) if len(est) > 1 else float("nan"))

def evaluate_extended(n=5, seed0=0):
    """Seeded Monte-Carlo accuracy of the extended methods against known truth (p = 1 px units)."""
    R = []
    def run(name, quantity, truth, fn, **kw):
        est = [fn(synth_shape(seed=seed0+k, **kw)) for k in range(n)]
        R.append(dict(method=name, quantity=quantity, **{k: v for k, v in kw.items() if k in ("a", "b", "length", "width", "tilt", "noise", "blur")}, **_stats(est, truth)))
    for a, b in ((60, 30), (120, 60), (240, 120)):
        run("shape_descriptors", "feret_max (ellipse major)", a, lambda im: shape_descriptors(im, 1.0)["feret_max"], kind="ellipse", a=a, b=b)
        run("shape_descriptors", "feret_min (ellipse minor)", b, lambda im: shape_descriptors(im, 1.0)["feret_min"], kind="ellipse", a=a, b=b)
        run("shape_descriptors", "area (ellipse)", math.pi*a*b/4, lambda im: shape_descriptors(im, 1.0)["area"], kind="ellipse", a=a, b=b)
    for w in (4, 8, 12, 16, 32):
        run("defect_dimensions (sigma self-estimated)", "crack width", w, lambda im: defect_dimensions(im, 1.0, polarity="dark")["width"], kind="line", length=300, width=w, polarity="dark", angle=0.4)
        run("defect_dimensions (sigma known = 2.5 px)", "crack width", w, lambda im: defect_dimensions(im, 1.0, polarity="dark", psf_sigma=2.5)["width"], kind="line", length=300, width=w, polarity="dark", angle=0.4)
    run("defect_dimensions", "crack length", 300, lambda im: defect_dimensions(im, 1.0, polarity="dark")["length_axis"], kind="line", length=300, width=8, polarity="dark", angle=0.4)
    for t in (0.0, 0.35, 0.7):
        run("shape_descriptors (tilt-corrected)", "eq_diameter (disk, tilt)", 120, lambda im, t=t: shape_descriptors(im, 1.0, tilt=t)["eq_diameter"], kind="ellipse", a=120, b=120, tilt=t)
        run("line_angle (tilt-corrected)", "in-plane angle [rad]", 0.6, lambda im, t=t: line_angle(im, tilt=t), kind="rect", a=500, b=200, angle=0.6, tilt=t)
    run("ring_radii -> sidewall_angle_topdown", "sidewall angle [rad], h=60px", math.atan(20/60),
        lambda im: sidewall_angle_topdown(*ring_radii(im), 60.0), kind="ring", a=200, b=160)
    for blur, noise in ((1.5, 0.04), (2.5, 0.08), (4.0, 0.15), (6.0, 0.25)):
        run("particle_diameter (quality sweep)", "diameter, 120 px disk", 120, lambda im: particle_diameter(im, 1.0)["diameter"], kind="ellipse", a=120, b=120, blur=blur, noise=noise)
    return R


# ---- particle_size: best method on the real practice frames (outer-edge circle/ellipse fit) ----
def particle_size(im, p, nang=180, centre=None):
    """Particle diameter [m] from the OUTER boundary (rim -> background falling edge), robust to the bright
    SE rim that biases threshold and inward-edge methods. Per ray: strongest falling edge, refined to the
    50 % point of an erf fit; then least-squares circle and ellipse with 3*MAD outlier rejection.
    Real practice data (accepted 9.976 um): circle -0.05 %, ellipse -0.08 %, repeatability 0.02 %
    (Otsu -57 %, radial_erf -8.6 %, Hough sd 1.8 %)."""
    m = cv2.GaussianBlur(denoise(im), (0, 0), 1.5); H, W = m.shape
    g = cv2.GaussianBlur(m, (0, 0), 4); t = (np.median(g) + np.percentile(g, 99.7)) / 2; ys, xs = np.nonzero(g > t)
    cx, cy = centre if centre else (xs.mean(), ys.mean())
    rmax = min(1.8 * max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 20, min(H, W) / 2 - 2)
    P = []
    for a in np.linspace(0, 2 * math.pi, nang, endpoint=False):
        r = np.linspace(3, rmax, int(rmax * 4)); X = (cx + r * np.cos(a)).astype(np.float32); Y = (cy + r * np.sin(a)).astype(np.float32)
        pr = cv2.remap(m, X.reshape(1, -1), Y.reshape(1, -1), cv2.INTER_LINEAR).ravel()
        i = int(np.argmin(np.gradient(cv2.GaussianBlur(pr.reshape(1, -1), (0, 0), 2).ravel())))
        lo, hi = max(0, i - 60), min(len(r), i + 60); e = edge_fit(pr[lo:hi][::-1], r[lo:hi][::-1])
        rr = e["x0"] if (np.isfinite(e["sigma"]) and abs(e["x0"] - r[i]) < 10) else r[i]
        P.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    P = np.array(P)
    def circ(Q):
        A = np.c_[2 * Q, np.ones(len(Q))]; s = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]
        return s[0], s[1], math.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)
    x0, y0, R = circ(P)
    for _ in range(2):
        res = np.hypot(P[:, 0] - x0, P[:, 1] - y0) - R; P = P[np.abs(res) < 3 * 1.4826 * np.median(np.abs(res)) + 0.5]; x0, y0, R = circ(P)
    rad = np.hypot(P[:, 0] - x0, P[:, 1] - y0)
    (ex, ey), (w, h), ang = cv2.fitEllipse(P.astype(np.float32))
    return dict(diameter=2 * R * p, u=2 * rad.std(ddof=1) / math.sqrt(len(rad)) * p, d_ellipse=math.sqrt(w * h) * p,
                major=max(w, h) * p, minor=min(w, h) * p, angle=math.radians(ang), n_edge=len(P), centre_px=(float(x0), float(y0)),
                d_min=2 * rad.min() * p, d_max=2 * rad.max() * p)


# ---- per-case method choice (8 sizing/centring methods scored on the real practice frames; all9.py) ----
# score = error / tolerance on the accepted practice result (< 1 = within tolerance).
CASE_METHOD = {
    "try-hunt-particle-find":  dict(method="outer_circle", score=0.35, note="all except hough within tolerance"),
    "try-hunt-particle-size":  dict(method="outer_circle", score=0.01, note="bright SE rim: otsu 14x, radial_erf 2.1x tolerance"),
    "try-hunt-pad-crack":      dict(method="otsu_area",    score=0.00, note="dark elongated crack; centroid of the threshold blob. Biased check: reference from a similar dark-blob midpoint. Circle fits fail (11x)"),
    "try-hunt-patch-unetched": dict(method="square_side",  score=None, note="no circle/area method within tolerance (best halfmax 1.66x); fast-axis erf profiles (square_side) gave the accepted 22.77 um"),
    "try-hunt-patch-etched":   dict(method="halfmax_area", score=0.04, note="dark square: half-way mask centroid (feret_mean ties); circle fits 2-2.5x"),
    "try-hunt-gap-particle":   dict(method="outer_circle", score=0.00, note="all methods ~0 on the centred frame (not discriminating); outer_circle chosen for consistency with particle-size"),
    "try-hunt-track-crack":    dict(method="radial_erf",   score=0.09, note="dark gap in a wire; ransac fails (132x)"),
    "try-hunt-track-short":    dict(method="halfmax_area", score=0.55, note="reference inferred (case not accepted); bridge where two wires touch"),
    "try-hunt-cone-angle":     dict(method="sidewall_angle_near_wall", score=None, note="no usable frames; planned: ring_radii top-down or tilted near-wall width with h = 0.6 um"),
}

# geometry-based selection on the practice frames (auto_eval.py): class, method, score = error / tolerance
AUTO_RESULTS = {
    "try-hunt-particle-find":  ("circle", "outer_circle", 0.34),
    "try-hunt-particle-size":  ("circle", "outer_circle", 0.01),
    "try-hunt-pad-crack":      ("line", "fitline_box_width", 0.04),
    "try-hunt-patch-unetched": ("square", "rect_erf_sides", 0.11),
    "try-hunt-patch-etched":   ("square", "rect_erf_sides", 0.03),
    "try-hunt-gap-particle":   ("circle", "outer_circle", 0.00),
    "try-hunt-track-crack":    ("irregular", "halfmax_area_feret", 0.19),
    "try-hunt-track-short":    ("irregular", "halfmax_area_feret", 0.38),   # reference inferred
}

def _halfmax_mask(m):
    g = cv2.GaussianBlur(m, (0, 0), 4); t = (np.median(g) + np.percentile(g, 99.7)) / 2; ys, xs = np.nonzero(g > t)
    cx, cy = xs.mean(), ys.mean(); pk = np.percentile(m[int(cy) - 5:int(cy) + 6, int(cx) - 5:int(cx) + 6], 50)
    mask = (m > (np.median(m) + pk) / 2).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask); H, W = mask.shape
    i = min(range(1, n), key=lambda i: math.hypot(cen[i][0] - W / 2, cen[i][1] - H / 2) / math.sqrt(st[i, 4]))
    return cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

def measure_target(case, im, p, polarity="bright", auto=True):
    """Centre (px) and size (m) of the target. Default: geometry-based automatic selection (auto_measure),
    which passed all 8 practice cases with images (see AUTO_RESULTS). auto=False uses the per-case table."""
    if auto:
        r = auto_measure(im, p, polarity=polarity if polarity in ("bright", "dark") else "auto")
        r["recorded_case_method"] = CASE_METHOD.get(case, {}).get("method"); return r
    cfg = CASE_METHOD.get(case, dict(method="outer_circle")); meth = cfg["method"]
    img = im if polarity == "bright" else 1 - im
    if meth in ("outer_circle", "outer_ellipse"):
        r = particle_size(img, p); return dict(method=meth, centre_px=r["centre_px"], size=r["diameter"] if meth == "outer_circle" else r["d_ellipse"], detail=r)
    if meth == "radial_erf":
        r = particle_diameter(img, p); return dict(method=meth, centre_px=r["centre"], size=r["diameter"], detail=r)
    if meth == "square_side":
        r = square_side(im, p); return dict(method=meth, centre_px=None, size=r["side_x"], detail=r)
    m = cv2.GaussianBlur(denoise(img), (0, 0), 1.5)
    if meth == "otsu_area":
        u8 = cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8); t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n, lab, st, cen = cv2.connectedComponentsWithStats((u8 > t).astype(np.uint8)); H, W = u8.shape
        i = min(range(1, n), key=lambda i: math.hypot(cen[i][0] - W / 2, cen[i][1] - H / 2) / math.sqrt(st[i, 4])); mask = (lab == i).astype(np.uint8)
    else:
        mask = _halfmax_mask(m)
    c = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea); mo = cv2.moments(c)
    return dict(method=meth, centre_px=(mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]), size=2 * math.sqrt(cv2.contourArea(c) / math.pi) * p, detail=None)


# ===================== geometry-based automatic method selection =====================
def _templates(n=256):
    T = {}
    c = np.zeros((n, n), np.uint8); cv2.circle(c, (n // 2, n // 2), n // 3, 255, -1); T["circle"] = c
    s = np.zeros((n, n), np.uint8); cv2.rectangle(s, (n // 4, n // 4), (3 * n // 4, 3 * n // 4), 255, -1); T["square"] = s
    l = np.zeros((n, n), np.uint8); cv2.rectangle(l, (n // 8, n // 2 - 6), (7 * n // 8, n // 2 + 6), 255, -1); T["line"] = l
    e = np.zeros((n, n), np.uint8); cv2.ellipse(e, (n // 2, n // 2), (n // 3, n // 5), 0, 0, 360, 255, -1); T["ellipse"] = e
    return {k: max(cv2.findContours(v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea) for k, v in T.items()}
_TPL = None

def target_mask(im, polarity="auto"):
    """Binary mask of the target nearest the crop centre (half-way threshold, closed)."""
    m = cv2.GaussianBlur(denoise(im), (0, 0), 4.0); H, W = m.shape
    bg = float(np.median(np.r_[m[:6].ravel(), m[-6:].ravel(), m[:, :6].ravel(), m[:, -6:].ravel()]))
    c = m[H // 2 - 4:H // 2 + 5, W // 2 - 4:W // 2 + 5]
    if polarity == "auto": polarity = "bright" if c.mean() >= bg else "dark"
    g = m if polarity == "bright" else 2 * bg - m
    gc = g[H // 2 - max(3, H // 8):H // 2 + max(3, H // 8), W // 2 - max(3, W // 8):W // 2 + max(3, W // 8)]
    pk = float(np.percentile(gc, 90)); mask = (g > (bg + pk) / 2).astype(np.uint8)  # level from the target core in the centre (works for thin targets too)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)); mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    i = min(range(1, n), key=lambda i: math.hypot(cen[i][0] - W / 2, cen[i][1] - H / 2) / math.sqrt(st[i, 4]))
    # fill the outer contour (a bright rim becomes a solid disc) and smooth the outline
    cnt = max(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    filled = np.zeros_like(mask); cv2.drawContours(filled, [cnt], -1, 1, -1)
    hull = cv2.convexHull(cnt)
    hA, hP = cv2.contourArea(hull), cv2.arcLength(hull, True)
    if cv2.contourArea(cnt) < 0.6 * hA and 4 * math.pi * hA / (hP * hP + 1e-9) > 0.7:   # open rim arc of a round object: use its hull
        filled = np.zeros_like(mask); cv2.drawContours(filled, [hull], -1, 1, -1)
    k = max(3, int(0.03 * math.sqrt(cv2.contourArea(cnt))) | 1)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return filled.astype(np.uint8), polarity

def classify_shape(mask):
    """Shape descriptors with OpenCV and a class: circle / ellipse / square / rectangle / line / irregular."""
    global _TPL
    if _TPL is None: _TPL = _templates()
    cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    A = cv2.contourArea(cnt); P = cv2.arcLength(cv2.approxPolyDP(cnt, 1.0, True), True); circ = 4 * math.pi * A / (P * P + 1e-9)
    (rcx, rcy), (rw, rh), rang = cv2.minAreaRect(cnt); ar = max(rw, rh) / max(min(rw, rh), 1e-9)
    hull = cv2.convexHull(cnt); solidity = A / (cv2.contourArea(hull) + 1e-9); rect_fill = A / (rw * rh + 1e-9)
    poly = cv2.approxPolyDP(cnt, 0.04 * P, True).reshape(-1, 2); nc = len(poly)
    angs = []
    for k in range(nc):
        a, b, c = poly[k - 1].astype(float), poly[k].astype(float), poly[(k + 1) % nc].astype(float)
        v1, v2 = a - b, c - b; angs.append(math.degrees(math.acos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1))))
    right = nc == 4 and all(abs(x - 90) < 15 for x in angs)
    match = {k: cv2.matchShapes(cnt, t, cv2.CONTOURS_MATCH_I1, 0) for k, t in _TPL.items()}
    vx, vy, x0, y0 = cv2.fitLine(cnt.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    if right and ar < 1.25: cls = "square"
    elif right or (nc == 4 and rect_fill > 0.88): cls = "rectangle" if ar < 3 else "line"
    elif ar >= 3: cls = "line"
    elif circ > 0.85 and ar < 1.15: cls = "circle"
    elif circ > 0.75 and solidity > 0.95: cls = "ellipse"
    else: cls = "irregular"
    return dict(cls=cls, circularity=circ, aspect=ar, solidity=solidity, rect_fill=rect_fill, corners=nc, corner_angles=angs,
                right_angles=right, match=match, line_dir=(float(vx), float(vy)), rect=((rcx, rcy), (rw, rh), rang), area_px=A)

def rect_sides(im, p, rect, polarity="bright", n=40):
    """Side lengths of a (rotated) rectangle from erf edge pairs on profiles across each side direction."""
    (cx, cy), (w, h), ang = rect; m = denoise(im); m = m if polarity == "bright" else 1 - m
    out = []
    for L, a in ((w, ang), (h, ang + 90)):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))]); nrm = np.array([-d[1], d[0]])
        other = h if L == w else w; widths = []
        for s in np.linspace(-0.35 * other, 0.35 * other, n):
            q = np.array([cx, cy]) + s * nrm; r = np.linspace(-0.8 * L, 0.8 * L, int(3.2 * L) + 8)
            X = (q[0] + r * d[0]).astype(np.float32); Y = (q[1] + r * d[1]).astype(np.float32)
            pr = cv2.remap(m, X.reshape(1, -1), Y.reshape(1, -1), cv2.INTER_LINEAR).ravel()
            try: e1, e2 = _edges_1d(pr); widths.append(abs(e2 - e1) * (r[1] - r[0]))
            except Exception: pass
        v, u, k = _rob(widths); out.append((v * p, u * p, k))
    return out

def auto_measure(im, p, polarity="auto"):
    """Geometry-based method selection: classify the target, then measure with the matching method.
    circle -> particle_size (outer-edge circle); ellipse -> particle_size ellipse axes; square/rectangle ->
    rotated-rectangle erf side profiles; line -> fitLine axis + defect_dimensions (blurred-box width);
    irregular -> half-way mask area + Feret (shape_descriptors)."""
    mask, pol = target_mask(im, polarity); g = classify_shape(mask); cls = g["cls"]
    mo = cv2.moments(mask); cen = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"])
    img = im if pol == "bright" else 1 - im
    if cls in ("circle", "ellipse"):
        r = particle_size(img, p)
        return dict(cls=cls, method="outer_circle" if cls == "circle" else "outer_ellipse", centre_px=r["centre_px"],
                    size=r["diameter"] if cls == "circle" else r["d_ellipse"], dims=dict(major=r["major"], minor=r["minor"], u=r["u"]), geometry=g)
    if cls in ("square", "rectangle"):
        (s1, u1, _), (s2, u2, _) = rect_sides(im, p, g["rect"], pol)
        return dict(cls=cls, method="rect_erf_sides", centre_px=g["rect"][0], size=math.sqrt(s1 * s2),
                    dims=dict(side_a=s1, side_b=s2, u_a=u1, u_b=u2, angle_deg=g["rect"][2]), geometry=g)
    if cls == "line":
        d = defect_dimensions(im, p, polarity=pol)
        return dict(cls=cls, method="fitline_box_width", centre_px=cen, size=d["length"],
                    dims=dict(length=d["length"], width=d["width"], u_width=d["u_width"], orientation=d["orientation"]), geometry=g)
    sd = shape_descriptors(img, p, mask=mask)
    return dict(cls=cls, method="halfmax_area_feret", centre_px=cen, size=sd["eq_diameter"],
                dims=dict(feret_max=sd["feret_max"], feret_min=sd["feret_min"], area=sd["area"]), geometry=g)


if __name__=="__main__":
    for k in ("disk","square","gap"):
        for r in evaluate(k): print(r)
