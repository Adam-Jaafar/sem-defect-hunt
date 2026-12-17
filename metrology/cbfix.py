import sys; sys.path.insert(0,'/w')
from agent import *
cid=sys.argv[1]; out=sys.argv[2]
x=Sess(open(f"/w/run_{cid}.sid").read().strip())
S=x.ro()["frameTime"]*1.1+0.2
C,B=x.get()["contrast"],x.get()["brightness"]
for i in range(10):
    x.set(contrast=C,brightness=B); im,ro=grab(x,settle=S); lo,md,hi=np.percentile(im,[1,50,99])
    print(i,round(C,1),round(B,1),round(lo,3),round(md,3),round(hi,3),ro.get("charging"),flush=True)
    if hi>=0.97 and lo>=0.9: B-=25
    elif hi>=0.97: C-=8
    elif lo<=0.02 and hi<0.1: B+=20
    elif lo<=0.02: B+=6
    elif hi-lo<0.25: C+=6
    else: break
    C=max(0,min(100,C)); B=max(-50,min(50,B))
im,ro=grab(x,out,settle=S); print(req("GET",x.p+"/state")["run"])
