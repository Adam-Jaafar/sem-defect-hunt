from sem import *
import re, cv2
def num(s):
    m=re.search(r"≈\s*([-\d.]+)",s or ""); return float(m.group(1)) if m else None
def meters(x):
    ro=x.ro(); p=ro["panel"]; return dict(sw=num(p.get("apMeta")),sc=num(p.get("scMeta")),gun=ro["gunTransmission"],xo=ro.get("xover"),ro=ro)
CL=lambda v:max(-1,min(1,v))
def vsolve(x,key,c,metric,d=0.15,settle=0.4):
    """meter ~ k*|p - p*| : 3-point exact solve on f^2"""
    f=[]
    for v in (c-d,c,c+d):
        x.set(**{key:CL(v)}); x.wait(settle); f.append(metric()**2)
    den=f[0]+f[2]-2*f[1]
    if den<=1e-9: a=c
    else: a=c-(f[2]-f[0])*d/(2*den)
    a=CL(max(c-1,min(c+1,a))); x.set(**{key:a}); return a
def psolve(x,key,c,metric,d=0.1,settle=0.3):
    """maximise metric, parabola on log"""
    f=[]
    for v in (c-d,c,c+d):
        x.set(**{key:CL(v)}); x.wait(settle); f.append(math.log(max(metric(),1e-6)))
    den=f[0]+f[2]-2*f[1]
    a = c-(f[2]-f[0])*d/(2*den) if den<-1e-9 else (c+d if f[2]>f[0] else c-d)
    a=CL(max(c-3*d,min(c+3*d,a))); x.set(**{key:a}); return a
def align_column(x):
    c=x.get()
    # gun tilt from crossover vector
    x.set(xover=True); x.wait(0.3); xo=x.ro().get("xover")
    if xo: x.set(gtX=CL(c["gtX"]-xo[0]),gtY=CL(c["gtY"]-xo[1]),xover=False)
    else: x.set(xover=False)
    x.wait(0.3)
    g=lambda: x.ro()["gunTransmission"]
    c=x.get()
    for k in ("gsX","gsY"): c[k]=psolve(x,k,c[k],g)
    log(ev="gun",T=g())
    c=x.get()
    sw=lambda: num(x.ro()["panel"]["apMeta"]); sc=lambda: num(x.ro()["panel"]["scMeta"])
    for it in range(2):
        if sw()>0.3:
            for k in ("apX","apY"): c[k]=vsolve(x,k,c[k],sw)
        if sc()>0.3:
            for k in ("scX","scY"): c[k]=vsolve(x,k,c[k],sc)
    m=meters(x); log(ev="column",sw=m["sw"],sc=m["sc"],gun=m["gun"]); return m
# ---------- image based ----------
def sharp(im):
    m=cv2.medianBlur((np.clip(im,0,1)*255).astype(np.uint8),3).astype(np.float32)
    a=cv2.GaussianBlur(m,(0,0),1.2); b=cv2.GaussianBlur(m,(0,0),4)
    d=a-b; return float((d*d).mean()/(m.mean()**2+1))*1e3
def grab(x,save=None,settle=None):
    st=x.wait(settle if settle else 0.35); im=x.image().astype(np.float32)/65535
    if save: Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8)).save(save)
    return im,st.get("readouts",{})
def autocb(x,target=0.45):
    for _ in range(3):
        im,ro=grab(x); c=x.get(); m,s=float(im.mean()),float(im.std())
        lo,hi=np.percentile(im,1),np.percentile(im,99.5)
        C=c["contrast"]; B=c["brightness"]
        if hi-lo<0.25 or hi-lo>0.85: C=C+ 8*math.log2(0.6/max(hi-lo,0.02))
        B=B+(target-(lo+hi)/2)*60
        C=max(0,min(100,C)); B=max(-50,min(50,B)); x.set(contrast=C,brightness=B)
        if 0.3<hi-lo<0.85 and abs((lo+hi)/2-target)<0.08: break
def focus_scan(x,span,n=7):
    c=x.get(); f0=c["focus"]; fs=np.linspace(f0-span,f0+span,n); sc=[]
    for f in fs:
        x.set(focus=float(f)); im,_=grab(x); sc.append(sharp(im))
    i=int(np.argmax(sc))
    if 0<i<n-1:
        y0,y1,y2=sc[i-1],sc[i],sc[i+1]; den=y0+y2-2*y1
        best=fs[i]+ (0.5*(y0-y2)/den*(fs[1]-fs[0]) if den<0 else 0)
    else: best=fs[i]
    x.set(focus=float(best)); log(ev="focus",fs=list(fs),sc=sc,best=best); return best,max(sc)
def stig_scan(x,span,n=5):
    c=x.get()
    for k in ("stigX","stigY"):
        vs=np.linspace(c[k]-span,c[k]+span,n); sc=[]
        for v in vs:
            x.set(**{k:CL(float(v))}); im,_=grab(x); sc.append(sharp(im))
        i=int(np.argmax(sc)); b=vs[i]
        if 0<i<n-1:
            den=sc[i-1]+sc[i+1]-2*sc[i]
            if den<0: b=vs[i]+0.5*(sc[i-1]-sc[i+1])/den*(vs[1]-vs[0])
        c[k]=CL(float(b)); x.set(**{k:c[k]})
    return c["stigX"],c["stigY"]
def focus_stig(x,mags=((300,1.5e-3),(1500,3e-4),(6000,6e-5))):
    for mag,span in mags:
        x.set(mag=mag); autocb(x)
        focus_scan(x,span); 
        if mag>=1500: stig_scan(x,0.3 if mag<5000 else 0.1); focus_scan(x,span/3,5)
