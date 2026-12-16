import sys,os; sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
cid=sys.argv[1]; mode=sys.argv[2] if len(sys.argv)>2 else "start"
r=req("POST",f"/v1/challenges/{cid}/{'restart' if mode=='restart' else 'start'}"); x=Sess(r["id"]); open(f"/w/run_{cid}.sid","w").write(x.sid)
print("sid",x.sid,flush=True)
im,ro=setup(x)
Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8)).save(f"/w/{cid}_ov.png")
print("ready",req("GET",x.p+"/state")["run"],flush=True)
