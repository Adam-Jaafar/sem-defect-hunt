"""Train one JEPA, six supervised fits and a frozen-feature navigation head."""
from pathlib import Path
import numpy as np,torch,time,sys,csv
from torch import nn
import torch.nn.functional as F
from model import MaskedJEPA,UNet,prep,normalized,seg_loss
torch.set_num_threads(1)
Path('weights').mkdir(exist_ok=True)
SEEDS=(17,29,43)
def data(name):
    d=np.load('work/'+name+'.npz')
    keys=('hi','lo') if name=='self' else ('hi','lo','mask','alt','mask2','kind','target')
    return {k:torch.from_numpy(d[k]) for k in keys}
def view(t):return prep(t[:,None])
def coarse(t):return F.interpolate(view(t),scale_factor=2,mode='bilinear',align_corners=False).contiguous(memory_format=torch.channels_last)
def embed(j,x):
    f=j.enc(x)[-1]
    return normalized(j.predict(torch.cat([f,torch.zeros_like(f[:,:1])],1)))
def unet():
    model=UNet();model.head=nn.Conv2d(8,8,1)
    return model.to(memory_format=torch.channels_last)
def navigator():
    return nn.Sequential(nn.Conv2d(48,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.Conv2d(48,24,3,padding=1),nn.BatchNorm2d(24),nn.SiLU(),nn.Conv2d(24,8,1))
def pool(a):
    return a.flatten(2).topk(5,-1).values.mean(-1)
def load(tag):
    m=MaskedJEPA() if tag=='jepa' else navigator() if tag=='nav' else unet()
    m.load_state_dict(torch.load('weights/'+tag+'.pt',map_location='cpu',weights_only=True))
    return m.to(memory_format=torch.channels_last).eval()
def train(tag,n,b,lr):
    seed=105 if tag in ('jepa','nav') else int(tag.split('_')[-1])
    torch.manual_seed(seed)
    d=data('self' if tag=='jepa' else 'train')
    if tag=='jepa':net=MaskedJEPA()
    elif tag=='nav':
        net=navigator()
        j=load('jepa')
        with torch.no_grad():z=torch.cat([embed(j,coarse(x)) for x in d['lo'].split(24)])
    else:
        net=unet()
        if tag.startswith('pre'):net.enc.load_state_dict(load('jepa').teacher.state_dict())
    net=net.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=lr,weight_decay=.005)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=n,pct_start=.095)
    torch.manual_seed(10100+seed)
    start=time.monotonic();losses=[]
    with open('weights/'+tag+'.csv','w') as f:
        out=csv.writer(f);out.writerow(['step','loss','elapsed_s','lr'])
        for i in range(n):
            ind=torch.randint(len(d['hi']),(b,));batch=torch.arange(b)
            if tag=='jepa':
                lo=coarse(d['lo'][ind]);hi=view(d['hi'][ind])
                for dim in (2,3):
                    if torch.rand(())<.5:lo,hi=lo.flip(dim),hi.flip(dim)
                mask=(torch.rand(b,1,6,6)<.32).float().repeat_interleave(2,-1).repeat_interleave(2,-2)
                mask[:b//4]=0
                ctx=net.enc(lo*(1-F.interpolate(mask,scale_factor=8,mode='nearest')))[-1]
                pred=normalized(net.predict(torch.cat([ctx,mask],1)))
                with torch.no_grad(): target=normalized(net.teacher(hi)[-1])
                w=mask+.32
                loss=((1-(pred*target).sum(1,keepdim=True))*w).sum()/w.sum()
            elif tag=='nav':
                ftrs=z[ind]
                cls=d['kind'][ind]
                pred=pool(net(ftrs))[batch,cls]
                loss=F.binary_cross_entropy_with_logits(pred,(d['target'][ind]>=0).float())
            else:
                cls=d['kind'][ind]
                sw=(cls==7)&(torch.rand(b)<.5)
                x=d['hi'][ind];y=d['mask'][ind]
                x[sw]=d['alt'][ind[sw]];y[sw]=d['mask2'][ind[sw]]
                for dim in (1,2):
                    if torch.rand(())<.5:x,y=x.flip(dim),y.flip(dim)
                if torch.rand(())<.25:x,y=x.transpose(-1,-2),y.transpose(-1,-2)
                x=view(x)*(.77+.46*torch.rand(b,1,1,1))+.23*torch.randn(b,1,1,1)
                x=x+torch.randn_like(x)*torch.rand(())*.12
                y=y[:,None].float()
                logits=net(x)[batch,cls][:,None]
                loss=seg_loss(logits,y)
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sch.step()
            if tag=='jepa':net.update(.987+.012*i/n)
            elapsed=time.monotonic()-start;losses.append(loss.item())
            out.writerow([i+1,loss.item(),elapsed,sch.get_last_lr()[0]])
            if i+1 in (10,50,n) or (i+1)%200==0:
                print(tag,i+1,round(np.mean(losses[-50:]),4),round(elapsed,2),flush=True);f.flush()
    torch.save(net.state_dict(),'weights/'+tag+'.tmp')
    Path('weights/'+tag+'.tmp').replace('weights/'+tag+'.pt')
if __name__=='__main__':
 for t in sys.argv[1:]:
    train(t,*( (1200,12,.002) if t=='jepa' else (500,48,.003) if t=='nav' else (1000,12,.0035) ))
