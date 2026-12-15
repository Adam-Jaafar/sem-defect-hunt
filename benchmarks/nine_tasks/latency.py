"""Warm CPU measurement per complete procedural scene. One thread, weights resident."""
from train import load,SEEDS
from infer import heat
from readout import measure
from evaluate import METHODS
import numpy as np,pandas as pd,time
nets={p:[load(p+'_'+str(s)) for s in SEEDS] for p in ['base','pre']}
j=load('jepa');head=load('nav')
d=dict(np.load('work/dev.npz'))
def score(x,k,mode):
    if mode=='cv':return heat(x,k,'cv')
    sets=[heat(x,k,mode,net) for net in nets[mode]]
    return np.mean([a for a,b in sets],axis=0),np.mean([b for a,b in sets],axis=0)
def trial(t,i):
    k=int(d['kind'][i]);ks=np.repeat(k,4)
    mode=['cv','base','pre','pre'][t]
    if t==3:
        s=heat(d['lo'][i:i+4],ks,'nav',j,head)[1]
        idx=i+np.argsort(-s)[:2]
    else:idx=i+np.arange(4)
    maps,s=score(d['hi'][idx],ks[:len(idx)],mode);best=s.argmax()
    bi=idx[best]
    alt=score(d['alt'][bi:bi+1],ks[:1],mode)[0][0] if k==7 else None
    measure(d['hi'][bi],maps[best],k,mode=='cv',alt)
rng=np.random.default_rng(500)
out=[]
for r in range(-1,10):
    for k in rng.permutation(8):
        i=int(k*52+rng.integers(52))*4
        for method in rng.permutation(4):
            start=time.perf_counter();trial(method,i);t=(time.perf_counter()-start)*1000
            if r>=0:out.append([METHODS[method],k,i,r,t])
pd.DataFrame(out,columns=['method','kind','dev_field','repeat','ms']).to_csv('results/cpu.csv',index=False)
print(pd.read_csv('results/cpu.csv').groupby('method').ms.quantile([.5,.9]))
