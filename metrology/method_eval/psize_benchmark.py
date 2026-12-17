"""Benchmark of particle-sizing algorithms on realistic synthetic SEM particles (known truth)."""
import sys, math, json, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/tmp/sdh/metrology")
import numpy as np, cv2
import metrology as M

def synth_particle(D=120, ecc=0.0, rim=0.5, blur=2.0, noise=0.06, shadow=0.15, dashes=300, seed=0, shape=(768,1024)):
    """Sphere-like particle: interior with a top-lit gradient, bright edge rim (SE edge effect), dark shadow
    on one side, Gaussian probe blur, shot noise, scan dashes. Truth: D = sqrt(a*b) (equivalent diameter)."""
    rng=np.random.default_rng(seed); H,W=shape; S=4
    a=D/2*(1+ecc)**0.5; b=D/2/(1+ecc)**0.5; th=rng.uniform(0,math.pi)
    cx,cy=W/2+rng.uniform(-6,6),H/2+rng.uniform(-6,6)
    yy,xx=np.mgrid[0:H*S,0:W*S].astype(np.float32)/S; X=xx-cx; Y=yy-cy
    u=X*math.cos(th)+Y*math.sin(th); v=-X*math.sin(th)+Y*math.cos(th); r=np.sqrt((u/a)**2+(v/b)**2)
    img=np.full(r.shape,0.35,np.float32)
    inside=r<=1
    img[inside]=0.55+0.15*(-Y[inside]/max(a,b))                                  # shading gradient
    img+=rim*np.exp(-((r-1)/0.06)**2)*(r<=1.0)                                    # bright rim just inside the edge
    sh=(r>1)&(r<1.35)&(Y>0); img[sh]-=shadow*np.exp(-(r[sh]-1)/0.15)              # shadow below
    im=cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA)
    im=cv2.GaussianBlur(im,(0,0),blur)+rng.normal(0,noise,(H,W)).astype(np.float32)
    for _ in range(dashes):
        y=rng.integers(0,H); x0=rng.integers(0,W-12); im[y,x0:x0+rng.integers(4,12)]=1
    return np.clip(im,0,1), 2*math.sqrt(a*b), (2*a,2*b)

def _pre(im): return cv2.GaussianBlur(M.denoise(im),(0,0),1.5)
def _centre(m):
    g=cv2.GaussianBlur(m,(0,0),4); t=(np.median(g)+np.percentile(g,99.7))/2; ys,xs=np.nonzero(g>t); return xs.mean(),ys.mean()

def a_otsu(im):
    m=_pre(im); u8=cv2.normalize(m,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    t,_=cv2.threshold(u8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); mask=(u8>t).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask); i=1+int(np.argmax(st[1:,4]))
    filled=cv2.morphologyEx((lab==i).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    cnt=max(cv2.findContours(filled,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    return 2*math.sqrt(cv2.contourArea(cnt)/math.pi)
def a_halfmax(im):
    m=_pre(im); bg=np.median(m); cx,cy=_centre(m); pk=np.percentile(m[int(cy)-5:int(cy)+6,int(cx)-5:int(cx)+6],50)
    mask=(m>(bg+pk)/2).astype(np.uint8); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    cnt=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    return 2*math.sqrt(cv2.contourArea(cnt)/math.pi)
def a_radial_erf(im): return M.particle_diameter(im,1.0)["diameter"]
def a_feret_mean(im):
    d=M.shape_descriptors(im,1.0); return 0.5*(d["feret_max"]+d["feret_min"])
def outer_edge_points(im,nang=180,cx=None,cy=None):
    m=_pre(im)
    if cx is None: cx,cy=_centre(m)
    g=cv2.GaussianBlur(m,(0,0),4); t=(np.median(g)+np.percentile(g,99.7))/2; ys,xs=np.nonzero(g>t)
    rmax=min(1.8*max(xs.max()-xs.min(),ys.max()-ys.min())/2+20, min(m.shape)/2-2)
    pts=[]
    for a in np.linspace(0,2*math.pi,nang,endpoint=False):
        r=np.linspace(3,rmax,int(rmax*4)); X=(cx+r*np.cos(a)).astype(np.float32); Y=(cy+r*np.sin(a)).astype(np.float32)
        pr=cv2.remap(m,X.reshape(1,-1),Y.reshape(1,-1),cv2.INTER_LINEAR).ravel()
        d=np.gradient(cv2.GaussianBlur(pr.reshape(1,-1),(0,0),2).ravel()); i=int(np.argmin(d))   # strongest falling edge outward
        lo,hi=max(0,i-60),min(len(r),i+60); e=M.edge_fit(pr[lo:hi][::-1],r[lo:hi][::-1])
        rr=e["x0"] if (np.isfinite(e["sigma"]) and abs(e["x0"]-r[i])<10) else r[i]; pts.append((cx+rr*math.cos(a),cy+rr*math.sin(a)))
    return np.array(pts)
def _circle(P):
    A=np.c_[2*P,np.ones(len(P))]; s=np.linalg.lstsq(A,(P**2).sum(1),rcond=None)[0]; return s[0],s[1],math.sqrt(s[2]+s[0]**2+s[1]**2)
def a_outer_circle(im):
    P=outer_edge_points(im); cx,cy,R=_circle(P)
    for _ in range(2):
        res=np.hypot(P[:,0]-cx,P[:,1]-cy)-R; P=P[np.abs(res)<3*1.4826*np.median(np.abs(res))+0.5]; cx,cy,R=_circle(P)
    return 2*R
def a_outer_ellipse(im):
    P=outer_edge_points(im); (cx,cy),(w,h),ang=cv2.fitEllipse(P.astype(np.float32))
    for _ in range(2):
        # algebraic residual approx: distance to ellipse via normalised radius
        c,s=math.cos(math.radians(ang)),math.sin(math.radians(ang)); X=P[:,0]-cx; Y=P[:,1]-cy
        u=X*c+Y*s; v=-X*s+Y*c; rn=np.sqrt((u/(w/2))**2+(v/(h/2))**2); res=(rn-1)*min(w,h)/2
        P=P[np.abs(res)<3*1.4826*np.median(np.abs(res))+0.5]; (cx,cy),(w,h),ang=cv2.fitEllipse(P.astype(np.float32))
    return math.sqrt(w*h)
def a_hough(im):
    m=_pre(im); u8=cv2.normalize(m,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    c=cv2.HoughCircles(u8,cv2.HOUGH_GRADIENT_ALT,dp=1.0,minDist=200,param1=150,param2=0.6,minRadius=8,maxRadius=400)
    if c is None: c=cv2.HoughCircles(u8,cv2.HOUGH_GRADIENT,dp=1,minDist=200,param1=80,param2=20,minRadius=8,maxRadius=400)
    if c is None: return float("nan")
    H,W=u8.shape; best=min(c[0],key=lambda q:math.hypot(q[0]-W/2,q[1]-H/2)); return 2*float(best[2])
def a_ransac_ellipse(im):
    m=_pre(im); u8=cv2.normalize(m,None,0,255,cv2.NORM_MINMAX).astype(np.uint8); e=cv2.Canny(u8,40,120)
    cx,cy=_centre(m); ys,xs=np.nonzero(e); d=np.hypot(xs-cx,ys-cy)
    P=np.c_[xs,ys].astype(np.float32); rng=np.random.default_rng(0); best=(0,None)
    # outer contour only: per angle bin keep the farthest edge point within a sane radius
    ang=(np.degrees(np.arctan2(ys-cy,xs-cx))%360).astype(int)//2; keep=[]
    for b in range(180):
        idx=np.nonzero(ang==b)[0]
        if len(idx): keep.append(idx[np.argmax(d[idx])])
    P=P[keep]
    for _ in range(200):
        smp=P[rng.choice(len(P),6,replace=False)]
        try: (ex,ey),(w,h),a=cv2.fitEllipse(smp)
        except Exception: continue
        if not (5<w<2000 and 5<h<2000): continue
        c,s=math.cos(math.radians(a)),math.sin(math.radians(a)); X=P[:,0]-ex; Y=P[:,1]-ey
        rn=np.sqrt(((X*c+Y*s)/(w/2))**2+((-X*s+Y*c)/(h/2))**2); inl=np.abs(rn-1)<0.04
        if inl.sum()>best[0]: best=(inl.sum(),inl)
    (ex,ey),(w,h),a=cv2.fitEllipse(P[best[1]]); return math.sqrt(w*h)

def crop_particle(im, k=1.6):
    """Pipeline step: find the particle (largest bright compact blob after dash removal) and crop ~3.2 D around it."""
    m=cv2.GaussianBlur(M.denoise(im),(0,0),3); bg=np.median(m); d=np.abs(m-bg); t=0.5*np.percentile(d,99.9)
    n,lab,st,cen=cv2.connectedComponentsWithStats((d>t).astype(np.uint8)); i=1+int(np.argmax(st[1:,4]))
    cx,cy=cen[i]; h=int(k*max(st[i,2],st[i,3]))+20; H,W=m.shape
    return im[max(0,int(cy)-h):min(H,int(cy)+h),max(0,int(cx)-h):min(W,int(cx)+h)]
ALGS={"otsu_area":a_otsu,"halfmax_area":a_halfmax,"radial_erf":a_radial_erf,"feret_mean":a_feret_mean,
      "outer_circle":a_outer_circle,"outer_ellipse":a_outer_ellipse,"hough":a_hough,"ransac_ellipse":a_ransac_ellipse}
CASES=[dict(D=40),dict(D=80),dict(D=160),dict(D=300),
       dict(D=160,rim=0.0),dict(D=160,rim=1.0),dict(D=160,ecc=0.25),dict(D=160,noise=0.15),dict(D=160,blur=4.0),dict(D=160,shadow=0.35)]
if __name__=="__main__":
    n=int(sys.argv[1]) if len(sys.argv)>1 else 4; rows=[]
    for c in CASES:
        res={k:[] for k in ALGS}; tm={k:0.0 for k in ALGS}
        for s in range(n):
            im,Dt,_=synth_particle(seed=s,**c); im=crop_particle(im)
            for k,f in ALGS.items():
                t0=time.time()
                try: v=f(im)
                except Exception: v=float("nan")
                tm[k]+=time.time()-t0; res[k].append(100*(v-Dt)/Dt)
        for k in ALGS:
            e=np.array(res[k]); ok=np.isfinite(e)
            rows.append(dict(case=c,alg=k,bias=float(np.nanmean(e)),sd=float(np.nanstd(e,ddof=1)) if ok.sum()>1 else float("nan"),
                             rmse=float(np.sqrt(np.nanmean(e**2))),fail=int((~ok).sum()),ms=1000*tm[k]/n))
    json.dump(rows,open("/tmp/psize_bench.json","w"),indent=1)
    cs=[json.dumps(c) for c in CASES]; print("RMSE % per case (rows) and algorithm (cols)")
    print("case".ljust(34)+"".join(k[:12].rjust(13) for k in ALGS))
    for c in CASES:
        print(json.dumps(c).ljust(34)+"".join(f"{[r for r in rows if r['case']==c and r['alg']==k][0]['rmse']:13.2f}" for k in ALGS))
    print("overall mean RMSE".ljust(34)+"".join(f"{np.mean([r['rmse'] for r in rows if r['alg']==k]):13.2f}" for k in ALGS))
    print("BIAS % (signed)")
    for c in CASES:
        print(json.dumps(c).ljust(34)+"".join(f"{[r for r in rows if r['case']==c and r['alg']==k][0]['bias']:13.2f}" for k in ALGS))
    print("max |bias|".ljust(34)+"".join(f"{np.max([abs(r['bias']) for r in rows if r['alg']==k]):13.2f}" for k in ALGS))
    print("ms per image".ljust(34)+"".join(f"{np.mean([r['ms'] for r in rows if r['alg']==k]):13.0f}" for k in ALGS))
