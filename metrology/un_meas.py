import sys,os; sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
import metrology as M
cid="try-hunt-patch-unetched"; x=Sess(open(f"/w/run_{cid}.sid").read().strip())
c=x.get(); p=0.127/800/1024
ft=x.ro()["frameTime"]; S=ft*1.1+0.2
def cb():
    for _ in range(6):
        im,ro=grab(x,settle=S); lo,hi=np.percentile(im,1),np.percentile(im,99); c=x.get(); print("cb",round(lo,3),round(hi,3),round(c["contrast"],1),round(c["brightness"],1))
        if hi>0.92: x.set(contrast=c["contrast"]-6,brightness=c["brightness"]-4)
        elif lo<0.05: x.set(brightness=c["brightness"]+6)
        elif hi-lo<0.3: x.set(contrast=c["contrast"]+4)
        else: return im,ro
    return im,ro
im,ro=cb()
H,W=im.shape; g=cv2.GaussianBlur(cv2.medianBlur((im*255).astype(np.uint8),5),(0,0),4).astype(np.float32)
ys,xs=np.nonzero(g>np.percentile(g,50)+0.6*(np.percentile(g,99.5)-np.percentile(g,50)))
print("sq centroid",xs.mean(),ys.mean(),xs.min(),xs.max(),ys.min(),ys.max()); goto_px(x,xs.mean(),ys.mean(),ro); im,ro=cb()
# focus sweep (full frame waits)
f0=x.get()["focus"]; r=[]
for f in np.linspace(f0-1.5e-4,f0+1.5e-4,11):
    x.set(focus=float(f)); im,_=grab(x,settle=S); r.append((s2(im),float(f)))
s=np.array([a for a,_ in r]); fs=np.array([b for _,b in r]); i=int(np.argmax(s)); sl=slice(max(0,i-2),i+3)
pp=np.polyfit(fs[sl],s[sl],2); best=float(-pp[1]/(2*pp[0])) if pp[0]<0 else fs[i]; x.set(focus=best); print("focus",best,[round(a,2) for a in s])
res=[]
for k in range(3):
    im,ro=grab(x,f"/w/un_m{k}.png",settle=S); pix=ro["hfw"]/im.shape[1]
    H,W=im.shape; crop=im[H//2-250:H//2+250, W//2-300:W//2+300]
    a=M.square_side(crop,pix); res.append(a); print(k,ro["hfw"],{q:(v if not isinstance(v,float) else float('%.4g'%v)) for q,v in a.items()})
sx=np.mean([a["side_x"] for a in res]); sy=np.mean([a["side_y"] for a in res])
print("SIDE_X",sx,"SIDE_Y",sy,"MEAN",(sx+sy)/2)
print(req("GET",x.p+"/state")["run"])
