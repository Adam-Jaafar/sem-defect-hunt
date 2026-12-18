import sys,json,numpy as np,cv2
sys.path.insert(0,'/w')
from blobs import blobs
cid=sys.argv[1]; meta=json.load(open(f"/w/tiles_{cid}.json")); out=[]
for m in meta:
    im=np.load(f"/w/tile_{cid}_{m['j']}_{m['i']}.npy")
    for br in (True,False):
        for b in blobs(im,k=5,thr=5,minA=6,bright=br)[:40]:
            if max(b['w'],b['h'])>60 or max(b['w'],b['h'])/max(1,min(b['w'],b['h']))>1.6: continue
            fill=b['a']/(b['w']*b['h'])
            if fill<0.55: continue
            p=m['hfw']/1024
            out.append(dict(tile=(m['j'],m['i']),br=br,**b,fill=round(fill,2),sx=m['sx']-(b['u']-512)*p,sy=m['sy']-(b['v']-384)*p))
def uniq(o):
    k=sum(1 for q in out if q is not o and q['br']==o['br'] and abs(q['a']-o['a'])<0.25*o['a'] and abs(q['w']-o['w'])<=3)
    return k
out=[o for o in out if uniq(o)<3]
out.sort(key=lambda o:-o['a']*o['peak'])
for o in out[:25]: print(o)
