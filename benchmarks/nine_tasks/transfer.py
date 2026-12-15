"""Blind stress panel: synthetic targets superposed on known-scale crops from seven sandbox views.
Intensities and shapes are deliberately different from the procedural renderer. Same crop on each pair.
"""
from pathlib import Path
from PIL import Image
from scipy import ndimage as nd,signal
import numpy as np,json
from scenes import X,Y,SCALE,bump
SOURCES=['mems_41','pad_41','layer1_41','layer3_41','lens_41','lens_41','gap_41']
def load(n):
    a=np.asarray(Image.open('captures/'+n+'.png')).astype('f')
    ro=json.load(open('captures/'+n+'.json'))['read']
    lo,hi=np.percentile(a,[1,99.7])
    return np.clip(34+(a-lo)*133/(hi-lo),0,239),ro['pixel']*1e6
def base(g,k,img,px):
    side=round(SCALE[k]*96/px)
    box=[(45,978,42,720),(398,612,272,501),(302,792,85,678),(325,726,84,682),
         (334,685,330,436),(334,685,330,436),(148,880,118,650)][k]
    u=g.integers(*box[:2]);v=g.integers(*box[2:])
    r=side//2
    a=np.asarray(Image.fromarray(img[v-r:v+r,u-r:u+r]).resize((96,96),Image.Resampling.LANCZOS)).copy()
    if k==3:a=a.T.copy()
    return a,u,v
def inject(g,a,k):
    f=g.uniform;x,y=f(23,73,2);val=0.
    if k==0:
        r=f(8,14);val=2*r*SCALE[k];d=np.hypot(X-x,Y-y)-r
        m=d<0
        b=np.where(m,117+17*(y-Y)/r+12*(x-X)/r,a)+bump(d,.86)*78
    if k==1:
        ang=f(0,np.pi);t=(X-x)*np.cos(ang)+(Y-y)*np.sin(ang);z=(Y-y)*np.cos(ang)-(X-x)*np.sin(ang)
        m=(np.abs(z-1.7*np.sin(t*.35)-.05*t)<f(.95,1.9))&(abs(t)<f(11,19));b=a-63*m
    if k in (2,3,6):
        row=nd.gaussian_filter1d(a.mean(1),1.1)
        pts=signal.find_peaks(row if k==2 else -row,distance=6,prominence=4)[0]
        pts=pts[(pts>=14)&(pts<=81)]
        if len(pts):y=float(g.choice(pts))
        v=Y-y
        if k==2:
            m=(abs(X-x+.13*v)<f(2.4,4.3))&(abs(v)<3.6)
            b=np.where(m,np.percentile(a,12),a)
        else:
            d=np.hypot(X-x,v)-(f(4.2,6.4) if k==3 else f(3.5,7.5))
            m=d<=0;b=np.where(m,129-2*v,a)+bump(d,.74)*64
    if k in (4,5):
        s=f(18,33);val=s*SCALE[k];d=np.maximum(abs(X-x),abs(Y-y))-s/2
        m=d<=0;b=np.where(m,np.median(a)+(-36 if k==4 else 11),a)+bump(d,.72)*29
    return b,m,np.array([x,y,val])
def build():
    pairs=[[],[]];origins=[]
    for k,n in enumerate(SOURCES):
        img,px=load(n)
        for i in range(40):
            seed=850001+1000*k+i
            g=np.random.default_rng(seed);target=int(g.integers(4))
            for j in range(4):
                a,u,v=base(g,k,img,px);origins.append([seed,j,n,u,v,px])
                if j==target:b,m,t=inject(g,a,k)
                noise=g.normal(0,3.4,a.shape);low=g.normal(0,3.,(48,48))
                for neg in (0,1):
                    pos=j==target and not neg
                    z=nd.gaussian_filter(b if pos else a,.64)+noise
                    h=np.uint8(np.clip(z,0,255))
                    l=np.uint8(np.clip(z.reshape(48,2,48,2).mean((1,3))+low,0,255))
                    ma=m.astype('u1') if pos else np.zeros_like(h)
                    pairs[neg].append((h,l,ma,h,ma,t if pos else [-1.,-1.,0.],k,seed,j,-1 if neg else target))
    for s,rows in zip(['composite','control'],pairs):
        np.savez('work/'+s+'.npz',**{k:np.array(v) for k,v in zip('hi lo mask alt mask2 truth kind seed tile target'.split(),zip(*rows))})
    import csv
    with open('results/crop_locations.csv','w') as f:
        out=csv.writer(f);out.writerow(['seed','tile_zero_based','source','u','v','native_um_per_px']);out.writerows(origins)
if __name__=='__main__':build()
