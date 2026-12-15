"""Procedural stress tests for the nine briefs. No server code or answer keys.
Distances in micrometres. Each scene has a 2 x 2 search area of local fields.
"""
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
import sys, time
N=96
Y,X=np.mgrid[:N,:N].astype('f')
KINDS=['particle','pad','open','short','missing','film','gap','taper']
TASKS=['Loose particle','Particle diameter','Cracked pad','Open track','Short circuit','Missing pillars','Unetched film','Electrode gap','Pillar taper']
KIND=[0,0,1,2,3,4,5,6,7]
SCALE=np.array([.65,.36,.105,.105,.55,.55,.045,.012])
TOL=np.array([2,.04,1.5,.6,.6,3,.03,.45,.10])
MEAS=(1,6,8)
SPLITS={'self':(100001,256),'train':(200001,448),'dev':(300001,52),'test':(810001,120),'stress':(820001,80),'blank':(830001,64),'nullval':(840001,64)}
def bump(d,s=1.1):return np.exp(-.5*(d/s)**2)
def field(g,k,pos,stress=False,final=False):
    f=g.uniform
    # Each family has a known upright layout, like a task-directed, levelled scan.
    x,y=f(20,76,2);m=np.zeros((N,N),bool)
    grad=(X-48)*f(-.14,.14)+(Y-48)*f(-.14,.14)
    b=f(28,62)+grad
    val=0.
    if k==0:
        pitch=f(15,34)
        u=abs((Y+f(0,pitch))%pitch-pitch/2)
        a=b+f(8,52)*(u<4)+f(12,50)*bump(u-4,.9)
        if g.random()<.6:
            d=abs(X-f(10,86))-f(2,10)
            a+=25*(d<0)+22*bump(d)
        for _ in range(g.integers(1,5)):
            d=np.hypot(X-f(0,96),Y-f(0,96))-f(1.,4.6)
            a+=50*(d<0)+50*bump(d,.70)
        if pos:
            r=f(7.2,15.4);val=2*r*SCALE[k]
            d=np.hypot(X-x,Y-y)-r
            m=d<=0
            a=np.where(m,b+f(46,96)+22*(y-Y)/r,a)+f(55,108)*bump(d,.82)-15*bump(d-2.5,1.0)
    elif k==1:
        x,y=f(24,72,2);pad=np.maximum(abs(X-47.5)-f(37,46),abs(Y-47.5)-f(37,46))
        a=b+f(52,94)*(pad<=0)+f(44,81)*bump(pad,.8)
        a+=nd.gaussian_filter(g.standard_normal(a.shape).astype('f'),2.1)*40
        for _ in range(3):
            d=np.hypot(X-f(10,86),Y-f(10,86))-f(.8,2.8)
            a+=f(-32,26)*(d<0)+13*bump(d,.65)
        # Shallow scratches are distractors.
        a-=f(6,22)*bump(Y-f(.25,.95)*X-f(-15,60),.7)
        if pos:
            t=f(0,np.pi);span=f(10,20)
            u=(X-x)*np.cos(t)+(Y-y)*np.sin(t)
            v=(Y-y)*np.cos(t)-(X-x)*np.sin(t)
            d=abs(v-f(.7,2.5)*np.sin(u*f(.28,.68)))-f(1.,2.2)
            m=(d<=0)&(abs(u)<=span)
            a-=m*f(59,109);a+=bump(d-.9,.5)*(abs(u)<=span)*22
    elif k in (2,3,6):
        p=f(11.5,17.5);w=p*f(.18,.29)
        y=f(20,76);x=f(16,80);v=Y-y+f(-.026,.026)*(X-x)
        z=v if k==2 else v+p/2
        u=abs((z+p*.5)%p-p*.5)-w
        a=b+f(45,88)*(u<0)+f(27,74)*bump(u,.66)
        s=f(.2,1.2)
        a-=f(11,28)*bump(Y-f(-8,79)-s*X,.65)
        for _ in range(g.integers(1,4)):
            a+=f(19,60)*bump(np.hypot(X-f(0,96),Y-f(0,96)),f(.5,1.6))
        if pos:
            if k==2:
                d=abs(X-x+f(-.3,.3)*v)-f(2.0,6.4)
                m=(d<=0)&(abs(v)<w+1)
                a=np.where((abs(v)<p*.5)&(d<0),b,a)+bump(d,.6)*(abs(v)<w+1)*32
            else:
                r=(p/2-w)*f(1.18,1.66) if k==3 else f(2.7,min(6.,p*.45))
                d=np.hypot((X-x)/f(.78,1.14),v)-r
                m=d<=0
                a=np.where(m,b+f(68,116)+18*(y-Y)/r,a)+f(42,97)*bump(d,.65)
    elif k in (4,5):
        p=f(4.5,8.4);r=p*f(.21,.36)
        dx=(X+f(0,p))%p-p*.5;dy=(Y+f(0,p))%p-p*.5
        d=np.hypot(dx,dy)-r
        a=b+f(10,28)+f(39,77)*(d<0)+bump(d,.47)*f(25,64)
        if g.random()<.6:
            a-=25*bump(np.hypot(X-f(0,96),Y-f(0,96)),f(2,5))
        if pos:
            side=f(16,34);val=side*SCALE[k]
            d=np.maximum(abs(X-x),abs(Y-y))-side*.5
            m=d<=0
            a=np.where(m,b+(f(-13,4) if k==4 else f(31,56)),a)+bump(d,.65)*f(20,54)
    else:
        x,y=f(24,72),f(31,65)
        val=np.deg2rad(f(4.,13.))
        r0=f(7.5,12.4);r1=r0+(.6/SCALE[k])*np.tan(val)
        def sideview(tilt):
            # Ideal side profiles along the tilt plane. No back-side occlusion model.
            L=.6*np.sin(np.deg2rad(tilt))/SCALE[k]
            t=(Y-y)/L+.5
            d=np.maximum(abs(X-x)-(r0+(r1-r0)*t),(abs(t-.5)-.5)*L)
            mask=(d<=0)&pos
            a=b+f(3,12)*np.cos(X*.12)+f(10,25)*bump(Y-88,2)
            if pos:a=a+mask*(f(64,104)+16*(.5-t))+f(36,77)*bump(d,.63)
            return a,mask
        a,m=sideview(30 if final else 45)
        a2,m2=sideview(45 if final else 60)
    gain=f(.84,1.16); sig=f(.46,.96) if not stress else f(1.1,1.7)
    noise=f(3,9) if not stress else f(11,18)
    def expose(arr,coarse=False):
        z=nd.gaussian_filter(arr,sig+(.6 if coarse else 0))
        z=z*gain+g.normal(0,noise,z.shape)+g.normal(0,noise*.26,(N,1))
        if coarse:
            z=z.reshape(48,2,48,2).mean((1,3))+g.normal(0,noise*.62,(48,48))
        return np.uint8(np.clip(z,0,255))
    hi,lo=expose(a),expose(a,True)
    alt=expose(a2) if k==7 else hi
    return hi,lo,m.astype('u1'),alt,(m2 if k==7 else m).astype('u1'),np.array([x,y,val] if pos else [-1,-1,0])
def make(split):
    base,n=SPLITS[split];t=time.time()
    multi=split not in ['train','self']
    out=[]
    for k in range(8):
        rows=[]
        for i in range(n):
            seed=base+1000*k+i
            rng=np.random.default_rng(seed)
            target=(int(rng.integers(4)) if multi else (0 if i%2==0 else -1)) if split not in ('blank','nullval') else -1
            for tile in range(4 if multi else 1):
                rows.append((*field(rng,k,tile==target,split=='stress',split not in ('train','self','dev')),k,seed,tile,target))
        out+=rows
    data={name:np.array(q) for name,q in zip('hi lo mask alt mask2 truth kind seed tile target'.split(),zip(*out))}
    Path('work').mkdir(exist_ok=True)
    np.savez('work/'+split+'.npz',**data)
    print(split,len(out),round(time.time()-t,2),flush=True)
if __name__=='__main__':
 for s in (sys.argv[1:] or SPLITS):make(s)
