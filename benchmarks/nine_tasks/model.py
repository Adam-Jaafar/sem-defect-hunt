"""Small matched encoders for masked latent prediction and U-Net segmentation."""
import torch
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
def block(c,o):
    return nn.Sequential(nn.Conv2d(c,o,3,1,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(),
                         nn.Conv2d(o,o,3,1,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
class Encoder(nn.Module):
    def __init__(self,cin=1):
        super().__init__()
        self.l0=block(cin,8);self.l1=block(8,16);self.l2=block(16,32);self.l3=block(32,48)
    def forward(self,x):
        a=self.l0(x)
        b=self.l1(F.max_pool2d(a,2));c=self.l2(F.max_pool2d(b,2));d=self.l3(F.max_pool2d(c,2))
        return a,b,c,d
class UNet(nn.Module):
    def __init__(self,cin=1):
        super().__init__()
        self.enc=Encoder(cin)
        self.up2=block(80,32);self.up1=block(48,16);self.up0=block(24,8)
        self.head=nn.Conv2d(8,1,1)
    def forward(self,x):
        a,b,c,d=self.enc(x)
        cat=lambda m,z:torch.cat([m,F.interpolate(z,scale_factor=2,mode='nearest')],1)
        y=self.up2(cat(c,d)); y=self.up1(cat(b,y));y=self.up0(cat(a,y))
        return self.head(y)
def normalized(z):
    return F.normalize(z-z.mean((2,3),keepdim=True),dim=1,eps=1e-5)
class MaskedJEPA(nn.Module):
    """Predict unseen local features of a second aligned normal scan.
    Encoder cannot see masked input pixels. The teacher sees a full independent exposure.
    A moving average and centered, unit-normalized features limit trivial collapse.
    """
    def __init__(self):
        super().__init__()
        self.enc=Encoder();self.teacher=deepcopy(self.enc).requires_grad_(False)
        self.predict=nn.Sequential(block(49,64),nn.Conv2d(64,48,1))
    def features(self,a,b,mask):
        v=F.interpolate(mask,scale_factor=8,mode='nearest')
        c=self.enc(a*(1-v))[-1]
        pred=normalized(self.predict(torch.cat((c,mask),1)))
        with torch.no_grad():
            target=normalized(self.teacher(b)[-1])
        return (1-(pred*target).sum(1,keepdim=True))*mask
    def forward(self,a,b):
        n=len(a)
        m=(torch.rand(n,1,6,6)<.32).float().repeat_interleave(2,-1).repeat_interleave(2,-2)
        return self.features(a,b,m).sum()/m.sum().clamp_min(1)
    @torch.no_grad()
    def update(self,m):
        for t,s in zip(self.teacher.parameters(),self.enc.parameters()):
            t.lerp_(s,1-m)
    @torch.no_grad()
    def anomaly(self,x):
        # Score every pixel using four balanced, complementary block masks.
        n,_,h,w=x.shape
        a=torch.arange(h//8)[:,None];b=torch.arange(w//8)[None,:]
        group=(a//2%2)*2+(b//2%2)
        z=0
        for i in range(4):
            m=(group==i).float()[None,None].expand(n,1,-1,-1)
            z=z+self.features(x,x,m)
        return F.interpolate(z,size=(h,w),mode='bilinear',align_corners=False)
def prep(x):
    return ((x.float()-66)/45).contiguous(memory_format=torch.channels_last)
def seg_loss(logits,y):
    p=logits.sigmoid()
    focal=(F.binary_cross_entropy_with_logits(logits,y,reduction='none')*(p-y).square()*(1+12*y)).mean()
    dice=(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
    return 3*focal+1-dice.mean()

