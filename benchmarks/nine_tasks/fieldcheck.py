"""Measure a visible particle rim for the supplemental cross-seed check."""
import numpy as np,json
from scipy import ndimage as nd,optimize
from PIL import Image
from pathlib import Path
def fit(name):
    a=np.asarray(Image.open('captures/'+name+'.png')).astype(float)
    p=json.load(open('captures/'+name+'.json'))['read'];px=1e6*p['pixel']
    img=nd.gaussian_filter(a,2.5)
    t=np.arange(180)*np.pi/90
    x0,y0=512,384
    for rep in range(3):
        rv=np.arange(5/px,15/px,.5)
        xx=x0+np.cos(t)[:,None]*rv;yy=y0+np.sin(t)[:,None]*rv
        vals=nd.map_coordinates(img,[yy,xx],order=1,mode='nearest')
        pick=vals.argmax(1);idx=np.arange(len(t))
        x=xx[idx,pick];y=yy[idx,pick]
        ok=(pick>2)&(pick<len(rv)-3)
        def fun(v):
            return np.hypot(x[ok]-v[0],y[ok]-v[1])-v[2]
        v=optimize.least_squares(fun,[x0,y0,10/px],loss='soft_l1',f_scale=3)
        x0,y0,r=v.x
    return dict(name=name,x_px=x0,y_px=y0,r_px=r,approx_diam_um=2*r*px,median_radial_residual_um=np.median(abs(v.fun))*px,rays=int(ok.sum()),stage_x=p['stage']['x']*1e6-(x0-512)*px,stage_y=p['stage']['y']*1e6-(y0-384)*px)
if __name__=='__main__':
 import pandas as pd
 df=pd.DataFrame([fit(p.stem) for p in sorted(Path('captures').glob('ring_*.png'))]);df.to_csv('results/visible_rims.csv',index=False);print(df.round(3).to_string(index=False))
