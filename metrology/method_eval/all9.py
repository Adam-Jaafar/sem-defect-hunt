import sys, math, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/tmp"); sys.path.insert(0,"/tmp/sdh/metrology")
import numpy as np, cv2
from PIL import Image
import metrology as M
from psize_benchmark import outer_edge_points, _circle, _pre, _centre

def load(f): return np.asarray(Image.open(f).convert("L")).astype(np.float32)/255
def crop(im, polarity, k=1.6):
    m=cv2.GaussianBlur(M.denoise(im),(0,0),3); bg=np.median(m); d=(m-bg) if polarity=="bright" else (bg-m)
    t=0.5*np.percentile(d,99.9); n,lab,st,cen=cv2.connectedComponentsWithStats((d>t).astype(np.uint8))
    H,W=m.shape; i=min(range(1,n),key=lambda i:math.hypot(cen[i][0]-W/2,cen[i][1]-H/2)/math.sqrt(st[i,4]))
    cx,cy=cen[i]; h=int(k*max(st[i,2],st[i,3]))+20; x0,y0=max(0,int(cx)-h),max(0,int(cy)-h)
    c=im[y0:min(H,int(cy)+h),x0:min(W,int(cx)+h)]; return (c if polarity=="bright" else 1-c), x0, y0
# --- 8 methods returning (cx, cy, D) in crop pixels ---
def _blob(mask):
    n,lab,st,cen=cv2.connectedComponentsWithStats(mask.astype(np.uint8)); H,W=mask.shape
    i=min(range(1,n),key=lambda i:math.hypot(cen[i][0]-W/2,cen[i][1]-H/2)/math.sqrt(st[i,4]))
    f=cv2.morphologyEx((lab==i).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); c=max(cv2.findContours(f,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    mo=cv2.moments(c); return mo["m10"]/mo["m00"],mo["m01"]/mo["m00"],2*math.sqrt(cv2.contourArea(c)/math.pi),c
def otsu(im):
    m=_pre(im); u8=cv2.normalize(m,None,0,255,cv2.NORM_MINMAX).astype(np.uint8); t,_=cv2.threshold(u8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU); return _blob(u8>t)[:3]
def halfmax(im):
    m=_pre(im); cx,cy=_centre(m); pk=np.percentile(m[int(cy)-5:int(cy)+6,int(cx)-5:int(cx)+6],50); return _blob(m>(np.median(m)+pk)/2)[:3]
def radial(im): r=M.particle_diameter(im,1.0); return r["centre"][0],r["centre"][1],r["diameter"]
def feret(im):
    m=_pre(im); cx,cy=_centre(m); pk=np.percentile(m[int(cy)-5:int(cy)+6,int(cx)-5:int(cx)+6],50); x,y,_,c=_blob(m>(np.median(m)+pk)/2)
    pts=c.reshape(-1,2).astype(float); a=np.linspace(0,math.pi,180,endpoint=False); pr=pts@np.c_[np.cos(a),np.sin(a)].T; cal=pr.max(0)-pr.min(0)+1
    return x,y,0.5*(cal.max()+cal.min())
def ocircle(im):
    P=outer_edge_points(im); cx,cy,R=_circle(P)
    for _ in range(2):
        res=np.hypot(P[:,0]-cx,P[:,1]-cy)-R; P=P[np.abs(res)<3*1.4826*np.median(np.abs(res))+0.5]; cx,cy,R=_circle(P)
    return cx,cy,2*R
def oellipse(im):
    P=outer_edge_points(im); (cx,cy),(w,h),a=cv2.fitEllipse(P.astype(np.float32)); return cx,cy,math.sqrt(w*h)
def hough(im):
    u8=cv2.normalize(_pre(im),None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    c=cv2.HoughCircles(u8,cv2.HOUGH_GRADIENT_ALT,dp=1.0,minDist=200,param1=150,param2=0.6,minRadius=4,maxRadius=600)
    if c is None: c=cv2.HoughCircles(u8,cv2.HOUGH_GRADIENT,dp=1,minDist=200,param1=80,param2=20,minRadius=4,maxRadius=600)
    H,W=u8.shape; b=min(c[0],key=lambda q:math.hypot(q[0]-W/2,q[1]-H/2)); return float(b[0]),float(b[1]),2*float(b[2])
def ransac(im):
    m=_pre(im); u8=cv2.normalize(m,None,0,255,cv2.NORM_MINMAX).astype(np.uint8); e=cv2.Canny(u8,40,120); cx,cy=_centre(m)
    ys,xs=np.nonzero(e); d=np.hypot(xs-cx,ys-cy); P=np.c_[xs,ys].astype(np.float32); ang=(np.degrees(np.arctan2(ys-cy,xs-cx))%360).astype(int)//2
    P=P[[np.nonzero(ang==b)[0][np.argmax(d[ang==b])] for b in range(180) if (ang==b).any()]]
    rng=np.random.default_rng(0); best=(0,None)
    for _ in range(200):
        try: (ex,ey),(w,h),a=cv2.fitEllipse(P[rng.choice(len(P),6,replace=False)])
        except Exception: continue
        if not (3<w<3000 and 3<h<3000): continue
        c,s=math.cos(math.radians(a)),math.sin(math.radians(a)); X=P[:,0]-ex; Y=P[:,1]-ey
        inl=np.abs(np.sqrt(((X*c+Y*s)/(w/2))**2+((-X*s+Y*c)/(h/2))**2)-1)<0.04
        if inl.sum()>best[0]: best=(inl.sum(),inl)
    (ex,ey),(w,h),a=cv2.fitEllipse(P[best[1]]); return ex,ey,math.sqrt(w*h)
METHODS={"otsu_area":otsu,"halfmax_area":halfmax,"radial_erf":radial,"feret_mean":feret,"outer_circle":ocircle,"outer_ellipse":oellipse,"hough":hough,"ransac_ellipse":ransac}
P="/tmp/p/"
CASES=[ # (case, files, hfw, polarity, kind, reference, tolerance)
 ("try-hunt-particle-find",[ "/tmp/sdh/metrology/images/pf_sub3.png"],0.127/2652.79,"bright","locate",(512,384),2e-6),
 ("try-hunt-particle-size",[P+f"ps3_{i}.png" for i in range(3)],0.127/3191.0,"bright","measure_d",9.976e-6,0.04),
 ("try-hunt-pad-crack",[P+"pc_final.png"],6.35e-5,"dark","locate",(521.0,383.5),1.5e-6),
 ("try-hunt-patch-unetched",["/tmp/sdh/metrology/images/unetched_un_a.png"],1.5875e-4,"bright","measure_side",22.77e-6,0.03),
 ("try-hunt-patch-etched",[P+"pe10_800_1.png"],0.127/800,"dark","locate",(512,384),3e-6),
 ("try-hunt-gap-particle",[P+"gp_sub.png"],1.5875e-5,"bright","locate",(512,384),4.5e-7),
 ("try-hunt-track-crack",[P+"try-hunt-track-crack_hv.png"],0.127/6000,"dark","locate",(512,396),6e-7),
 ("try-hunt-track-short",[P+"try-hunt-track-short_final.png"],0.127/6000,"bright","locate*",(511.3,384.3),6e-7),
 ("try-hunt-cone-angle",[],None,None,"measure_angle",None,0.10)]
summary=[]
for cid,files,hfw,pol,kind,ref,tol in CASES:
    if not files or not all(__import__("os").path.exists(f) for f in files):
        summary.append(dict(case=cid,kind=kind,best=None,note="no usable image (case not solved)",scores={})); continue
    p=hfw/1024; scores={}
    for name,fn in METHODS.items():
        errs=[]
        for f in files:
            im=load(f)
            if f.endswith("unetched_un_a.png"): im=im[:555]                     # bottom rows were stale in that frame
            try:
                c,x0,y0=crop(im,pol); cx,cy,D=fn(c); cx+=x0; cy+=y0
                if kind.startswith("locate"): errs.append(math.hypot(cx-ref[0],cy-ref[1])*p/tol)            # fraction of tolerance
                elif kind=="measure_d": errs.append(abs(D*p-ref)/ref/tol)
                elif kind=="measure_side": errs.append(abs(D*math.sqrt(math.pi)/2*p-ref)/ref/tol)          # side = sqrt(area)
            except Exception: errs.append(float("nan"))
        scores[name]=float(np.nanmean(errs)) if np.isfinite(errs).any() else float("nan")
    ok={k:v for k,v in scores.items() if np.isfinite(v)}; best=min(ok,key=ok.get) if ok else None
    summary.append(dict(case=cid,kind=kind,best=best,best_err=ok.get(best),scores=scores))
json.dump(summary,open("/tmp/all9.json","w"),indent=1)
print("error as fraction of tolerance (<1 = within tolerance); * = reference inferred (case not accepted)")
print("case".ljust(26)+"".join(k[:11].rjust(12) for k in METHODS)+"   BEST")
for s in summary:
    print((s["case"].replace("try-hunt-","")+("*" if s["kind"]=="locate*" else "")).ljust(26)+"".join((f"{s['scores'][k]:12.2f}" if s["scores"] else "         n/a") for k in METHODS)+"   "+str(s["best"]))
