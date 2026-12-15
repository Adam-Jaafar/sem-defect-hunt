"""Build a private, portable review document. All thumbnails are derived from the original rasters."""
from pathlib import Path
import base64,io,json,sys
from PIL import Image
import numpy as np,pandas as pd
from scenes import TASKS,KIND,TOL,SCALE
from evaluate import METHODS,ALTS
def jpeg(a,q=86,w=None):
    im=Image.fromarray(a)
    if w:im=im.resize((w,round(im.height*w/im.width)),Image.Resampling.LANCZOS)
    out=io.BytesIO();im.save(out,format='JPEG',quality=q)
    return base64.b64encode(out.getvalue()).decode('ascii')
def raster(name):
    a=np.array(Image.open('captures/'+name+'.png')).astype('f')
    lo,hi=np.percentile(a,[.55,99.8])
    return np.uint8(np.clip((a-lo)*255/max(hi-lo,1),0,255))
def shot(name):
    m=json.load(open('captures/'+name+'.json'))
    r=m['read']
    return dict(n=name,src=jpeg(raster(name),87,768),mag=r['mag'],width=round(r['hfw']*1e6,3),tilt=round(r['stage']['tilt']*180/np.pi,2),x=round(r['stage']['x']*1e6,3),y=round(r['stage']['y']*1e6,3),t=round(m['wall'],2),kv=round(m['target'].get('hv',15000)/1000,1))
def live():
    out=[]
    for path in sorted(Path('captures').glob('route*.plan')):
        plan=json.load(open(path));name=path.stem
        keys=[name+'_'+str(i) for i in range(2)]
        if not all(Path('captures/'+k+'.png').exists() for k in keys):continue
        f=shot(plan['source']);f['boxes']=[[p['u'],p['v'],plan['side']] for p in plan['candidates'][:2]]
        shots=[f,shot(keys[0]),shot(keys[1])]
        if plan['k']==0:
            add='ring_'+name.split('_')[1]
            if Path('captures/'+add+'.png').exists():
                p=json.load(open('captures/'+add+'.plan'))
                f['boxes'].append([p['u'],p['v'],50]);shots.append(shot(add))
                from fieldcheck import fit
                rim=fit(add)
                shots[-1]['rim']=[rim['x_px'],rim['y_px'],rim['r_px'],rim['approx_diam_um']]
        out.append(dict(name=name,k=plan['k'],frames=shots))
    pics=['angle0_41','angle45_41','refocus_0','refocus_30','refocus_45','settled_0','settled_30','settled_45','aligned_0','aligned_30','aligned_45']
    out.append(dict(name='tilt_41',k=7,frames=[shot(n) for n in pics if Path('captures/'+n+'.png').exists()]))
    return out
def stitch(a):return a.reshape(2,2,96,96).transpose(0,2,1,3).reshape(192,192)
def encode(split):
    d=np.load('work/'+split+'.npz'); x=d['hi'];ks=d['kind'];seed=d['seed'];alt=d['alt']
    u={}
    for i in range(0,len(x),4):
        u[int(seed[i])]=[jpeg(stitch(x[i:i+4]),85),jpeg(stitch(alt[i:i+4]),85) if ks[i]==7 else '']
    Path('work/pics_'+split+'.json').write_text(json.dumps(u))
    print(split,len(u),flush=True)
def make():
    r=pd.read_csv('results/trials.csv')
    file=Path(__file__).with_name('review_template.html').read_text()
    data=dict(names=METHODS,kind=KIND,tasks=TASKS,scale=SCALE.tolist(),tol=TOL.tolist(),shots=live(),images={},rows={},summary={})
    for split in ['test','stress','blank','composite','control']:
        data['images'][split]=json.load(open('work/pics_'+split+'.json'))
        a=r[(r.split==split)&(r.method.isin(METHODS))].copy()
        a['idx']=a.method.map(dict(zip(METHODS,range(4))))
        a=a.sort_values(['task','seed','idx'])
        data['rows'][split]={}
        for t,b in a.groupby('task'):
            core=b[['seed','target_tile','true_x','true_y','truth']].iloc[::4]
            info=b[['tile','x','y','value','alarm','success','loc_um','rel_pct','order','within','scans','correct_tile']]
            vals=json.loads(info.to_json(orient='values',double_precision=5))
            data['rows'][split][int(t)]=[row+[vals[4*i:4*i+4]] for i,row in enumerate(json.loads(core.to_json(orient='values',double_precision=5)))]
        metric='alarm' if split in ['blank','control'] else 'success'
        data['summary'][split]=a.groupby(['task','idx'])[metric].mean().unstack().mul(100).round(1).values.tolist()
    content=json.dumps(data,separators=(',',':'),allow_nan=False)
    Path('SEM_Review.html').write_text(file.replace('__BUNDLED__',content))
    print('Bytes',len(content))
if __name__=='__main__':
 if sys.argv[1:]:
    for s in sys.argv[1:]:encode(s)
 else:make()
