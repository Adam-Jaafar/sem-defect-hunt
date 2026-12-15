"""Optional follow-up after checking the autonomous picks. Requires matching device views."""
from PIL import Image
import numpy as np,json,sys
from scipy import ndimage as nd
from pathlib import Path
def suggest(seed):
    def im(i):return nd.gaussian_filter(np.array(Image.open(f'captures/mems_{i}.png'),float),1.1)
    a=im(seed);b=np.median([im(i) for i in (41,73,89) if i!=seed],axis=0)
    res=np.maximum(0,a-b)
    # Score elevated rings, requiring angular coverage rather than a single bright edge.
    score=np.zeros_like(res);t=np.arange(20)*2*np.pi/20
    for r in (7,8,9,10,11,12):
        s=np.stack([np.roll(res,(round(r*np.sin(v)),round(r*np.cos(v))),(0,1)) for v in t])
        s.sort(axis=0)
        score=np.maximum(score,s[4:15].mean(0))
    score[:28]=0;score[-28:]=0;score[:38,:]=0;score[:,:38]=0;score[:,-38:]=0
    v,u=np.unravel_index(score.argmax(),score.shape)
    px=json.load(open(f'captures/mems_{seed}.json'))['read']['pixel']*1e6
    return dict(u=int(u),v=int(v),x=(512-int(u))*px,y=(384-int(v))*px)
if __name__=='__main__':
 for seed in (41,73,89):print(seed,suggest(seed))
