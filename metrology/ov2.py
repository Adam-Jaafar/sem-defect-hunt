import sys,os; sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
cid=sys.argv[1]; x=Sess(open(f"/w/run_{cid}.sid").read().strip())
sx,sy=float(sys.argv[2]),float(sys.argv[3])
x.set(stageX=sx,stageY=sy,contrast=40,brightness=0)
for _ in range(4):
    im,ro=grab(x,settle=1.7); lo,hi=np.percentile(im,1),np.percentile(im,99.5); c=x.get()
    print(round(lo,3),round(hi,3),c["contrast"],c["brightness"])
    if hi>0.97: x.set(contrast=c["contrast"]-8)
    elif hi-lo<0.3: x.set(contrast=c["contrast"]+6)
    elif (lo+hi)/2>0.6: x.set(brightness=c["brightness"]-8)
    elif (lo+hi)/2<0.3: x.set(brightness=c["brightness"]+8)
    else: break
im,ro=grab(x,f"/w/{cid}_ov2.png",settle=1.7); print(req("GET",x.p+"/state")["run"])
