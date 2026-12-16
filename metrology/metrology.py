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


if __name__=="__main__":
    for k in ("disk","square","gap"):
        for r in evaluate(k): print(r)
