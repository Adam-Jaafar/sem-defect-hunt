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

if __name__=="__main__":
    for k in ("disk","square","gap"):
        for r in evaluate(k): print(r)
