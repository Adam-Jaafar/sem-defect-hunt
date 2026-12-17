import sys, math, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,"/tmp"); sys.path.insert(0,"/tmp/sdh/metrology")
import numpy as np, importlib, metrology as M
from all9 import CASES, load
import cv2
def crop(im,pol,k=1.4):
    """pipeline crop: the target is centred before measuring -> component nearest the frame centre"""
    m=cv2.GaussianBlur(M.denoise(im),(0,0),3); bg=np.median(m); d=(m-bg) if pol=="bright" else (bg-m)
    n,lab,st,cen=cv2.connectedComponentsWithStats((d>0.5*np.percentile(d,99.9)).astype(np.uint8)); H,W=m.shape
    i=min(range(1,n),key=lambda i:math.hypot(cen[i][0]-W/2,cen[i][1]-H/2)) ; cx,cy=cen[i]; h=int(k*max(st[i,2],st[i,3]))+20
    x0,y0=max(0,int(cx)-h),max(0,int(cy)-h); return im[y0:min(H,int(cy)+h),x0:min(W,int(cx)+h)],x0,y0
best=json.load(open("/tmp/all9.json")); bmap={b["case"]:b for b in best}
print("case".ljust(18),"class".ljust(10),"method".ljust(20),"circ  AR   corners right  score  | best-of-8 score (method)")
rows=[]
for cid,files,hfw,pol,kind,ref,tol in CASES:
    if not files: print(cid.replace("try-hunt-","").ljust(18),"no frames"); continue
    p=hfw/1024; errs=[]; info=None
    for f in files:
        im=load(f)
        if f.endswith("unetched_un_a.png"): im=im[:555]
        c,x0,y0=crop(im,pol,k=1.4)
        r=M.auto_measure(c if pol=="bright" else c, p, polarity=pol); info=r
        cx,cy=r["centre_px"]; cx+=x0; cy+=y0
        if kind.startswith("locate"): errs.append(math.hypot(cx-ref[0],cy-ref[1])*p/tol)
        elif kind=="measure_d": errs.append(abs(r["size"]-ref)/ref/tol)
        elif kind=="measure_side":
            s=r["dims"].get("side_a",r["size"]); errs.append(abs(s-ref)/ref/tol)
    g=info["geometry"]; sc=float(np.mean(errs)); b=bmap[cid]
    rows.append(dict(case=cid,cls=info["cls"],method=info["method"],score=sc,best8=b.get("best_err"),best8_method=b.get("best"),geometry={k:g[k] for k in ("circularity","aspect","solidity","corners","right_angles")},size=info["size"],dims=info["dims"]))
    print(cid.replace("try-hunt-","").ljust(18),info["cls"].ljust(10),info["method"].ljust(20),f"{g['circularity']:.2f} {g['aspect']:4.1f} {g['corners']:5d} {str(g['right_angles']):5s} {sc:6.2f}  | {b.get('best_err') if b.get('best_err') is None else round(b['best_err'],2)} ({b.get('best')})")
json.dump(rows,open("/tmp/auto_eval.json","w"),indent=1,default=float)
