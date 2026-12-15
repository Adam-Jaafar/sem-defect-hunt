"""Common geometry readout. Uses no labels, seed, target tile or hidden properties."""
import numpy as np
from scipy import ndimage as nd
from scenes import X,Y,SCALE
def component(z,k,cv):
    # Threshold relative to the peak to separate the local candidate from the alarm gate.
    a=z.astype('f')
    if not a.max():return (47.5,47.5),np.zeros_like(a,bool)
    ratio=([.42,.32,.42,.42,.48,.55,.46,.39][k] if cv else .5)
    lab,n=nd.label(a>=ratio*a.max(),structure=np.ones((3,3)))
    mass=np.bincount(lab.ravel(),weights=a.ravel())
    idx=np.argmax(mass[1:])+1
    region=lab==idx
    w=region*a
    return (float((X*w).sum()/w.sum()),float((Y*w).sum()/w.sum())),region
def circle(image,origin):
    # Robust estimate from the radial secondary-electron ridge, with centre refinement.
    img=nd.gaussian_filter(image.astype('f'),.57)
    t=np.arange(64)*np.pi/32
    c,s=np.cos(t)[:,None],np.sin(t)[:,None]
    x,y=origin
    for _ in range(3):
        r=np.arange(4,20,.33)[None,:]
        v=nd.map_coordinates(img,[y+s*r,x+c*r],order=1,mode='nearest')
        j=v.argmax(1);p=r[0,j];u=x+p*c[:,0];w=y+p*s[:,0]
        good=(j>0)&(j<r.shape[-1]-1)&(abs(p-np.median(p))<4)
        if good.sum()<20:return (*origin,np.nan)
        xx,yy=u[good]-x,w[good]-y
        dx,dy,rs=np.linalg.lstsq(np.stack([2*xx,2*yy,np.ones_like(xx)],1),xx**2+yy**2,rcond=None)[0]
        if np.hypot(dx,dy)>4:return (*origin,np.nan)
        x+=dx;y+=dy
    return x,y,2*np.sqrt(max(0,rs+dx*dx+dy*dy))*SCALE[0]
def square(image,origin):
    # Edge of the flat patch is typically the first intensity ridge before the lattice.
    x,y=origin
    a=nd.gaussian_filter(image.astype('f'),.52)
    widths=[]
    for z,c,d in [(a,x,y),(a.T,y,x)]:
        line=z[max(0,int(d)-6):int(d)+7].mean(0)
        edge=[]
        for sign in [-1,1]:
            ii=(c+sign*np.arange(5,22)).round().astype(int)
            if ii.min()<0 or ii.max()>=len(line):return np.nan
            h=line[ii]
            peaks=np.where((h[1:-1]>h[:-2])&(h[1:-1]>=h[2:])&(h[1:-1]>np.mean(line[max(0,int(c)-4):int(c)+5])+8))[0]+1
            j=peaks[0] if len(peaks) else np.argmax(h)
            if j==0 or j==len(h)-1:return np.nan
            l,m,r=h[j-1:j+2];delta=.5*(l-r)/min(-1.e-5,float(l-2*m+r))
            edge.append(ii[j]+sign*np.clip(delta,-.5,.5))
        widths.append(edge[1]-edge[0])
    return np.mean(widths)*SCALE[5]
def slope(mask,tilt):
    w=mask.sum(1);yy=np.where(w>6)[0]
    if len(yy)<19:return np.nan
    yy=yy[3:-3]
    drdy=np.polyfit(yy,w[yy]*.5,1)[0]
    return np.arctan(drdy*np.sin(np.deg2rad(tilt)))
def measure(img,z,k,cv,second=None):
    (x,y),m=component(z,k,cv);val=np.nan
    if k==0:x,y,val=circle(img,(x,y))
    elif k==5:val=square(img,(x,y))
    if k==0:val/=0.9421  # fixed median ridge ratio from 52 development fields
    if k==5:val/=1.0246  # same rule for square side
    elif k==7 and second is not None:
        _,m2=component(second,k,cv)
        v1=slope(m,30);v2=slope(m2,45)
        val=(v1+v2)/2 if min(v1,v2)>0 and np.isfinite([v1,v2]).all() else np.nan
    return x,y,val,m
