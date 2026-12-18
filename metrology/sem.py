import os, io, json, time, math, requests, numpy as np
from PIL import Image
BASE="https://virtual-sem-hackathon.bracara-photonics.com"
KEY=os.environ["SEM_KEY"]
S=requests.Session(); S.headers["X-API-Key"]=KEY
LOGF=open("log.jsonl","a")
def log(**k):
    k["ts"]=time.time(); LOGF.write(json.dumps(k,default=str)+"\n"); LOGF.flush()
def req(m,p,body=None,raw=False):
    last=None
    for i in range(50):
        try: r=S.request(m,BASE+p,json=body,timeout=120)
        except requests.RequestException as e: last=str(e); time.sleep(5); continue
        if r.status_code in (429,502,503,504): last=r.text[:200]; time.sleep(float(r.headers.get("Retry-After",3))); continue
        if r.status_code>=400: raise RuntimeError(f"{m} {p} {r.status_code} {r.text[:400]}")
        return r.content if raw else (r.json() if r.content else {})
    raise RuntimeError("retries: "+str(last))
class Sess:
    def __init__(s,sid): s.sid=sid; s.p=f"/v1/sessions/{sid}"
    def schema(s): return req("GET",s.p+"/schema")
    def state(s): return req("GET",s.p+"/state")
    def ro(s): return req("GET",s.p+"/readouts")
    def get(s): return req("GET",s.p+"/controls")
    def set(s,**v):
        v={k:(float(a) if isinstance(a,(np.floating,np.integer)) else a) for k,a in v.items()}
        try: r=req("POST",s.p+"/controls",{"values":v})
        except RuntimeError as e: r={"err":str(e)}
        log(ev="set",sid=s.sid,v=v,r=r); return r
    def act(s,n): r=req("POST",s.p+"/actions",{"name":n}); log(ev="act",n=n); return r
    def wait(s,t): return req("POST",s.p+"/wait",{"seconds":min(60,max(0.001,t))})
    def image(s): return np.asarray(Image.open(io.BytesIO(req("GET",s.p+"/image",raw=True))),dtype=np.uint16)
    def acquire(s,save=None):
        ro=s.ro(); st=s.wait(ro["frameTime"]+0.05); im=s.image()
        if save: Image.fromarray((im>>8).astype(np.uint8)).save(save)
        return im.astype(np.float32)/65535, st["readouts"]
    def submit(s,**a): r=req("POST",s.p+"/submit",{"answer":a}); log(ev="submit",a=a,r=r); return r
