import sys,os; sys.path.insert(0,'/w'); os.chdir('/w')
from agent import *
cid=sys.argv[1]; sx,sy=float(sys.argv[2]),float(sys.argv[3])
x=Sess(open(f"/w/run_{cid}.sid").read().strip())
x.set(stageX=sx,stageY=sy,mag=1500,dwell=1e-6)
for mag in (1500,3000):
    x.set(mag=mag); im,ro=grab(x,settle=1.6); b=big_object(im); print(mag,b)
    if b: goto_px(x,b["u"],b["v"],ro)
f=focus(x,x.get()["focus"],6e-5,9)
im,ro=grab(x,f"/w/{cid}_meas.png",settle=1.6); b=big_object(im); print(b)
def halfmax_d(im):
    m=cv2.medianBlur((np.clip(im,0,1)*255).astype(np.uint8),5).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),1.5)
    H,W=m.shape; bg=np.median(m); pk=np.percentile(m[H//2-20:H//2+20,W//2-20:W//2+20],90)
    mask=(m>(bg+pk)/2).astype(np.uint8); n,lab,st,cen=cv2.connectedComponentsWithStats(mask)
    i=lab[H//2,W//2] or 1+int(np.argmax(st[1:,4])); a=st[i,4]
    cnt=cv2.findContours((lab==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0]
    (_, _),(w,h),_=cv2.minAreaRect(cnt)
    return 2*np.sqrt(a/np.pi),w,h
deq,w,h=halfmax_d(im); p=ro["hfw"]/im.shape[1]
print("hfw",ro["hfw"],"deq_m",deq*p,"w_m",w*p,"h_m",h*p)
print(req("GET",x.p+"/state")["run"])
