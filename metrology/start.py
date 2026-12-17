import sys, os
sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
cid=sys.argv[1]
x=Sess(req("POST",f"/v1/challenges/{cid}/start")["id"]); open(f"/w/run_{cid}.sid","w").write(x.sid)
im,ro=setup(x)
Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8)).save(f"/w/{cid}_ov.png")
print(json.dumps(blobs(im)[:8])); print(req("GET",x.p+"/state")["run"])
