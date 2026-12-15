"""Offline view selection from calibrated ETD frames and task IDs. No network access."""
import numpy as np,json,sys
from pathlib import Path
from PIL import Image
from infer import heat
from train import load
from scenes import SCALE
def raw(name):
    return np.array(Image.open('captures/'+name+'.png')),json.load(open('captures/'+name+'.json'))['read']
def window(a,x,y,w,n):
    b=Image.fromarray(a.astype('f')).crop((round(x-w/2),round(y-w/2),round(x+w/2),round(y+w/2))).resize((n,n),Image.Resampling.LANCZOS)
    return np.asarray(b)
def normal(a):
    v=a.astype('f')
    # Remove gross line-to-line charging before estimating the display scale on metalens.
    p,q=np.percentile(v,[.8,99.8])
    return np.uint8(np.clip(32+155*(v-p)/max(q-p,1),0,255))
def tiles(name,k):
    a,ro=raw(name); b=normal(a); px=ro['pixel']*1e6
    side=round(SCALE[k]*96/px)
    params={1:(506,392),2:(530,385),3:(556,385),6:(500,380),4:(512,384),5:(512,384),7:(512,384)}
    if k==0:
        loc=[(u,v) for v in range(40,744,36) for u in range(40,991,36)]
    else:
        cx,cy=params[k];side=min(side,368)
        loc=[(cx+dx*side/2,cy+dy*side/2) for dy in (-1,1) for dx in (-1,1)]
    lo=np.stack([window(b,u,v,side,48) for u,v in loc])
    if k==3:lo=lo.transpose(0,2,1).copy()
    return lo,loc,side,ro
def rank(name,k,net,head):
    lo,loc,side,ro=tiles(name,k)
    scores=np.concatenate([heat(chunk,np.repeat(k,len(chunk)),'nav',net,head)[1] for chunk in np.array_split(lo,(len(lo)+23)//24)])
    candidates=[]
    for idx in np.argsort(-scores):
        u,v=loc[idx]
        if any(np.hypot(u-p['u'],v-p['v'])<side*.8 for p in candidates):continue
        x=ro['stage']['x']*1e6-(u-512)*ro['pixel']*1e6
        y=ro['stage']['y']*1e6-(v-384)*ro['pixel']*1e6
        if max(abs(x),abs(y))>597:continue
        candidates.append(dict(u=float(u),v=float(v),x=float(x),y=float(y),score=float(scores[idx]),index=int(idx)))
        if len(candidates)>=4:break
    mag=int(round(127000*.75/(SCALE[k]*96)))
    return dict(source=name,k=k,side=side,mag=mag,candidates=candidates)
if __name__=='__main__':
 net=load('jepa');head=load('nav')
 for name,k in [('mems_41',0),('pad_41',1),('layer1_41',2),('layer3_41',3),('lens_41',4),('lens_41',5),('gap_41',6)]:
    print(name,k,rank(name,k,net,head)['candidates'][0])
