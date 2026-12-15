"""Score individual fields before simulating access order. Never read held-out labels here."""
import time,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scenes import *
def classical(im,k):
    a=nd.gaussian_filter(im.astype('f'),.72)
    if k==0:
        # bright compact elevation above both line backgrounds
        b=np.maximum(np.median(a,axis=0,keepdims=True),np.median(a,axis=1,keepdims=True))
        q=nd.gaussian_filter(np.maximum(a-b,0),6.0)
        q[:8]=0;q[-8:]=0;q[:,:8]=0;q[:,-8:]=0
    elif k==1:
        q=np.maximum(0,nd.gaussian_filter(a,4)-a)
        q[(X<13)|(Y<13)|(X>82)|(Y>82)]=0
        q=nd.gaussian_filter(q,1.05)
    elif k in (2,3,6):
        ref=np.median(a,axis=1,keepdims=True)
        q=(ref-a) if k==2 else (a-ref)
        q=nd.gaussian_filter(np.maximum(q,0),1.3)
    elif k==4:
        q=nd.gaussian_filter(np.maximum(0,np.median(a)-a),2.2)
    elif k==5:
        sd=np.sqrt(np.maximum(0,nd.uniform_filter(a*a,7)-nd.uniform_filter(a,7)**2))
        q=nd.gaussian_filter(np.maximum(np.median(sd)-sd,0),1.3)*4
    else:
        q=np.maximum(a-np.median(a),0)
    q[:4]=0;q[-4:]=0;q[:,:4]=0;q[:,-4:]=0
    return q
def heat(x,ks,mode,net=None,head=None,low=False):
    if mode=='cv':
        z=np.stack([classical(a,k) for a,k in zip(x,ks)])
        s=np.partition(z.reshape(len(x),-1),-18,axis=-1)[:,-18:].mean(-1)
        return np.clip(z,0,255).astype('uint8'),s
    import torch
    from train import view,coarse,embed,pool
    with torch.inference_mode():
        i=torch.arange(len(x))
        t=torch.from_numpy(np.ascontiguousarray(x));k=torch.as_tensor(ks,dtype=torch.long)
        if mode=='nav':
            return None,pool(head(embed(net,coarse(t))))[i,k].numpy()
        z=net(coarse(t) if low else view(t))[i,k]
        s=z.flatten(1).topk(18,1).values.mean(1).numpy()
        return (255*z.sigmoid()).round().byte().numpy(),s
def cache(tag,splits):
    net=head=None; mode=tag.split('_')[0]
    if tag!='cv':
        from train import load
        net=load('jepa' if tag=='nav' else tag)
        if tag=='nav':head=load('nav')
    for split in splits:
        path=Path('work/'+split+'_'+tag+'.npz')
        if path.exists():continue
        d=np.load('work/'+split+'.npz')
        ks=d['kind'];n=len(ks);row={}
        jobs=[('lo',True,'guide')] if mode=='nav' else [('hi',False,'main'),('alt',False,'second')]
        if mode in ('base','pre'):jobs.append(('lo',True,'guide'))
        for attr,low,label in jobs:
            t=time.monotonic();mask=ks==7 if label=='second' else np.ones(n,bool)
            arr=d[attr][mask];k=ks[mask];maps=[];scores=[]
            for i in range(0,len(k),24):
                z,s=heat(arr[i:i+24],k[i:i+24],mode,net,head,low)
                scores.append(s)
                if label!='guide':maps.append(z)
            if not len(scores):continue
            if maps:row[label]=np.concatenate(maps)
            row[label+'_score']=np.concatenate(scores)
            row[label+'_secs']=time.monotonic()-t
        np.savez(str(path)+'.part.npz',**row);Path(str(path)+'.part.npz').replace(path)
        print(tag,split,n,round(sum(v for k,v in row.items() if 'secs' in k),2),flush=True)
if __name__=='__main__':
 cache(sys.argv[1],sys.argv[2:] or ['dev','nullval','test','stress','blank'])
