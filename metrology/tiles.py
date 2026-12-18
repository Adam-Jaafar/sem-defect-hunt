import sys,os; sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
cid=sys.argv[1]; mag=float(sys.argv[2]); n=int(sys.argv[3]); span=float(sys.argv[4])
x=Sess(open(f"/w/run_{cid}.sid").read().strip())
x.set(mag=mag,res="1024x768",dwell=1e-6); hfw=0.127/mag; ft=x.ro()["frameTime"]; print("frameTime",ft)
xs=np.linspace(-span,span,n); ys=np.linspace(-span,span,n)
thumbs=[]; meta=[]
for j,yy in enumerate(ys):
    row=[]
    for i,xx in enumerate(xs if j%2==0 else xs[::-1]):
        x.set(stageX=float(xx),stageY=float(yy)); im,ro=grab(x,settle=ft*1.15+0.1)
        np.save(f"/w/tile_{cid}_{j}_{i if j%2==0 else n-1-i}.npy",im)
        meta.append(dict(j=j,i=(i if j%2==0 else n-1-i),sx=float(xx),sy=float(yy),hfw=ro["hfw"]))
json.dump(meta,open(f"/w/tiles_{cid}.json","w"))
# mosaic
T=[[None]*n for _ in range(n)]
for m in meta: T[m["j"]][m["i"]]=cv2.resize(cv2.medianBlur((np.load(f"/w/tile_{cid}_{m['j']}_{m['i']}.npy")*255).clip(0,255).astype(np.uint8),3),(512,384),interpolation=cv2.INTER_AREA)
mos=np.vstack([np.hstack(r) for r in T]); cv2.imwrite(f"/w/mosaic_{cid}.png",mos)
print(req("GET",x.p+"/state")["run"])
