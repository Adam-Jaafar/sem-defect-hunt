"""The strict solver for one task. Receives a microscope, never submits an answer."""
from __future__ import annotations
from dataclasses import dataclass
import math
import json
from pathlib import Path
import re
import time
import cv2
import numpy as np
from features import regions, defects, detect, measure, grating, cone, search
from features.spec import TaskSpec

UM = 1e-6
LOC = {'patch-etched':3., 'pad-crack':1.5, 'particle-find':2., 'track-crack':.6,
       'track-short':.6, 'gap-particle':.45}
MEAS = {'patch-unetched':.03, 'particle-size':.04, 'cone-angle':.10}
TASKS = tuple(LOC) + tuple(MEAS)
SPEC = TaskSpec(size=(4*UM,10.5*UM))

class Stop(Exception):
    """An inconclusive run must not send a guess."""

@dataclass
class Hit:
    x: float
    y: float
    size: float
    strength: float
    source: str
    def distance(self, other):
        return math.hypot(self.x-other.x,self.y-other.y)

def drift(ro):
    m = re.search(r'charge drift\s*([0-9.eE+-]+)\s*(nm|[µμu]m|mm)',str((ro.get('panel') or {}).get('stageMeta','')),re.I)
    return float(m[1])*{'n':.001,'m':1000}.get(m[2][0].lower(),1.) if m else None

def valid(img):
    a = img[::3,::3]
    return (np.mean(a<128)<.65 and np.mean(a>65400)<.6 and
            float(np.std(cv2.blur(a.astype('f'),(3,3))))>160)

def quality(img):
    """Local structural energy at two scales, with noise estimated from differences."""
    a = img.astype('f')/65535
    b = cv2.GaussianBlur(a,(0,0),1.35)
    d = b-cv2.GaussianBlur(b,(0,0),3.5)
    # remove horizontal streaks in wide, featureless areas
    d -= .5*np.median(d[:,::5],axis=1)[:,None]
    block = cv2.blur(d*d,(15,15))[::6,::6]
    return float(np.mean(np.partition(block.ravel(),-40)[-40:]) / (1e-5+np.mean((a-b)**2)))

def line_score(img, axis):
    """Average along parallel edges before differentiating across them."""
    if not valid(img):
        return 0.
    profile=img[156:612,220:804].mean(axis=axis,dtype=np.float32)
    return float(np.std(np.diff(cv2.GaussianBlur(profile,(1,5),1).ravel())))

def midpoint(offset, scores):
    ids=[i for i in range(1,len(scores)-1) if scores[i]>max(scores[i-1],scores[i+1])]
    peaks=sorted(ids,key=lambda i:-scores[i])
    if len(peaks)>=2:
        a,b=sorted(peaks[:2])
        if b-a>=2 and min(scores[a],scores[b])>.46*max(scores) and min(scores[a:b+1])<.93*min(scores[a],scores[b]):
            return (offset[a]+offset[b])/2, (offset[b]-offset[a])/300.
    return offset[int(np.argmax(scores))],0.

def central_film(img,ro,lens):
    """The unetched square can fill entire rings near the lens centre.
    In that case subtraction of a radial median removes the target itself.
    Require a filled square and independently resolve the four sides instead.
    """
    px=ro['pixel']
    cx,cy=(lens[0]+lens[2])/2,(lens[1]+lens[3])/2
    radius=42*UM
    rect=defects.clip_box((cx-radius,cy-radius,cx+radius,cy+radius),ro,img.shape)
    if rect is None:
        return []
    l,b,r,d=rect
    a=img[b:d,l:r].astype('f')/65535.
    sm=cv2.GaussianBlur(a,(0,0),max(1.,.6*UM/px))
    mid,hi=np.percentile(sm,(50,99.6))
    if hi-mid<.055:
        return []
    cutoff=mid+.62*(hi-mid)
    out=[]
    for _,u,v,w,h,n,_ in defects.components(sm>cutoff,60)[0]:
        if not (.86<w/h<1.16 and n>.86*w*h and min(w,h)*px>4*UM):
            continue
        if min(u,v,r-l-u-w,d-b-v-h)<max(w,h)*.32:
            continue
        sides=[]
        contrasts=[]
        for image,x,y,width,height in ((a,u,v,w,h),(a.T,v,u,h,w)):
            profile=image[y+height//4:y+3*height//4].mean(axis=0)
            smooth=cv2.GaussianBlur(profile,(1,5),1.).ravel()
            pair=defects.edge_pair(smooth,x,x+width)
            if pair is None:
                break
            inner=np.median(smooth[x+width//4:x+3*width//4])
            k=max(2,width//8)
            outside=max(np.median(smooth[x-2*k:x-k]),np.median(smooth[x+width+k:x+width+2*k]))
            if inner-outside<.45*(hi-mid):
                break
            sides.append(pair)
            contrasts.append(float(inner-outside))
        if len(sides)!=2:
            continue
        eu,ev=sides
        su,sv=eu[1]-eu[0],ev[1]-ev[0]
        if min(su,sv)<15 or abs(su-sv)>.04*max(su,sv):
            continue
        x,y=defects.stage(l+sum(eu)/2,b+sum(ev)/2,ro)
        if math.hypot(x-cx,y-cy)<.9*max(su,sv)*px:
            noise=max(.001,float(defects.mad(a-sm)))
            # Use the weaker axis and allow for spatially correlated samples.
            strength=min(contrasts)*math.sqrt(min(w,h)/8)/noise
            if strength>=4.5:
                out.append(Hit(x,y,(su+sv)*px/2,strength,'four_edges'))
    return out

def candidates(task,img,ro,reg,zoom=False):
    if not valid(img):
        return []
    px=ro['pixel']
    if task.startswith('particle'):
        if not zoom:
            hits=detect.propose(img,ro,SPEC)
            return [Hit(c.x,c.y,c.size,c.p,'survey') for c in hits if c.p>=.1 and 2.1*UM<c.size<16*UM]
        v=detect.verify(img,ro,SPEC)
        if not v or v.p<.79:
            return []
        u=512-(v.x-ro['stage']['x'])/px
        y=384-(v.y-ro['stage']['y'])/px
        r=v.size/(2*px)
        if min(u,y,1024-u,768-y)<r+4:
            return []
        size,err=measure.diameter(img,ro,u,y,r)
        edge=measure.edge_width(img,ro,u,y,r)
        if not (size and edge and 0<edge<.13*size and err<.023*size and abs(size/v.size-1)<.14):
            return []
        return [Hit(v.x,v.y,size,v.p,'radial')]
    out=[]
    for f in defects.find(task,img,ro,reg):
        if f.ok and f.size>0 and f.snr>=4.5 and (task!='patch-unetched' or f.err<.05*f.size):
            out.append(Hit(f.x,f.y,f.size,f.snr,'shape'))
    if task=='patch-unetched' and not out:
        out=central_film(img,ro,reg['lens'])
    if task=='gap-particle':
        # A compact grain is brighter than BOTH sides at the same scan row.
        # Finger ends and horizontal streaks usually fail this two-sided test.
        compact=[]
        radius=max(1,round(.17*UM/px))
        shift=max(4,round(1.1*UM/px))
        a=cv2.GaussianBlur(img.astype('f')/65535,(0,0),max(1.2,.14*UM/px))
        residual=a-np.maximum(np.roll(a,shift,1),np.roll(a,-shift,1))
        for box in reg['combs']:
            roi=defects.clip_box(box,ro,img.shape,round(2*UM/px))
            if not roi:continue
            l,b,r,d=roi
            for _,x,y,w,h,n,(u,v) in defects.components(residual[b:d,l:r]>.095,5)[0]:
                span=max(w,h)*px
                if not (.3*UM<span<1.45*UM and max(w,h)<2.1*min(w,h) and n>.38*w*h):
                    continue
                u+=l
                v+=b
                if min(u,1023-u,v,767-v)<=shift:continue
                strength=float(residual[round(v),round(u)])
                if strength>.13:
                    compact.append(Hit(*defects.stage(u,v,ro),span,150*strength,'gap'))
        for obj in out:
            u=round(512-(obj.x-ro['stage']['x'])/px)
            v=round(384-(obj.y-ro['stage']['y'])/px)
            if shift<u<1024-shift and 0<v<768 and residual[v,u]>.06 and obj.size>.38*UM:
                obj.strength=min(obj.strength,14.)
                compact.append(obj)
        out=compact
    if task.startswith('track'):
        crack=task=='track-crack'
        box=reg['m4' if crack else 'm3']
        # Keep only residuals that physically alter the expected wire/gap intensity.
        # For a bridge compare along the wire, where fixed row noise cancels.
        roi=defects.clip_box(box,ro,img.shape,8)
        if not roi:
            return []
        l,b,r,d=roi
        data=img[b:d,l:r]
        g=grating.describe_grating(data,min_contrast=.045)
        if g and g.axis==int(not crack) and abs(g.pitch_px*px/UM/(1.58 if crack else .73)-1)<.24:
            for obj in grating.grating_candidates(data,px,'break' if crack else 'bridge',g=g):
                x,y=defects.stage(obj.u+l,obj.v+b,ro)
                if obj.info['scratch'] or obj.info['spans']<.53 or obj.info['snr']<6:
                    continue
                if box[0]-2*UM<x<box[2]+2*UM and box[1]-2*UM<y<box[3]+2*UM:
                    out.append(Hit(x,y,obj.size_m,obj.info['snr'],'grating'))
        filtered=[]
        for hit in out:
            u=round(512-(hit.x-ro['stage']['x'])/px)
            v=round(384-(hit.y-ro['stage']['y'])/px)
            w=max(1,round(.105*UM/px))
            if min(u,1023-u,v,767-v)<w:
                continue
            a=img[:,u-w:u+w+1] if crack else img[v-w:v+w+1].T
            j=v if crack else u
            k=round(3.2*UM/px)
            cut=a[max(0,j-k):j+k].mean(axis=1)
            swing=(np.median(cut)-a[j-w:j+w+1].mean())/65535 * (1 if crack else -1)
            if swing>.060 and (zoom or hit.source=='shape' or hit.strength>12):
                hit.strength*=min(1.5,swing/.12)
                filtered.append(hit)
        out=filtered
    return sorted(out,key=lambda h:-h.strength)[:12]

def register_target(task,first,last):
    """Check a pair of level frames using a common physical grid.

    Each input is (image, readouts, Hit). Use the *frame* stage from Undrift,
    not the last stage command. Its axes oppose the image axes. Returned
    residuals measure relative motion only, never a constant absolute offset.
    """
    if task not in ('track-short','track-crack','gap-particle'):
        return dict(ok=False,why='unsupported')
    tol=LOC[task]*UM
    a,b=first[2],last[2]
    def fail(why):
        return dict(ok=False,why=why)
    try:
        px=max(float(f[1]['pixel']) for f in (first,last))
        for im,ro,h in (first,last):
            stage=ro['stage']
            pose=[stage.get('tilt',0.),math.remainder(stage.get('rot',0.)+ro.get('srot',0.),2*math.pi)]
            if (not np.isfinite([*pose,h.x,h.y,h.size,stage['x'],stage['y']]).all()
                or max(map(abs,pose))>1e-4 or im.shape!=(768,1024)
                or not 0<ro['pixel']<=.12*UM or h.size<=0):
                return fail('geometry')
        if first[1].get('detector')!=last[1].get('detector'):
            return fail('detector')
    except (TypeError,KeyError,ValueError,OverflowError):
        return fail('geometry')
    if b.size/last[1]['pixel']<15 or a.distance(b)>.85*tol:
        return fail('inconsistent detections')
    # Resample around the first detection, so the only translation left
    # is motion relative to the reported stage positions. Keep work bounded.
    px=max(px,.012*UM)
    radius=max(12,math.ceil(min(2.5*UM,max(1.1*UM,1.2*a.size))/px))
    margin=math.ceil(1.25*tol/px)+2
    side=radius+margin
    grid=np.arange(-side,side+1,dtype=np.float32)*px
    tiles=[]
    for im,ro,h in (first,last):
        p=ro['pixel']
        u=512+(ro['stage']['x']-a.x+grid)/p
        v=384+(ro['stage']['y']-a.y+grid)/p
        if min(u[0],v[0],1023-u[-1],767-v[-1])<1:
            return fail('insufficient overlap')
        crop=cv2.remap(im,*np.meshgrid(u.astype('f'),v.astype('f')),cv2.INTER_LINEAR)
        # Remove the repeating background along the conductors and comb.
        q=cv2.GaussianBlur(crop.astype('f'),(0,0),max(1.,.055*UM/px))
        q-=np.median(q,axis=0 if task=='track-crack' else 1,keepdims=True)
        if task=='track-crack':
            q=-q
        noise=max(1e-6,1.4826*float(np.median(np.abs(q))))
        centre=q[side-3:side+4,side-3:side+4]
        if not np.isfinite(q).all() or (h is a and centre.max()<4*noise):
            return fail('weak structure')
        tiles.append(np.maximum(q-2*noise,0))
    templ=tiles[0][margin:-margin,margin:-margin]
    if not np.any(templ) or not np.any(tiles[1]):
        return fail('flat')
    match=cv2.matchTemplate(tiles[1],templ,cv2.TM_CCORR_NORMED)
    _,score,_,(x,y)=cv2.minMaxLoc(match)
    if score<.65 or min(x,y,2*margin-x,2*margin-y)<1:
        return fail('weak or clipped peak')
    yy,xx=np.ogrid[:match.shape[0],:match.shape[1]]
    alt=match[(xx-x)**2+(yy-y)**2>(.85*tol/px)**2]
    if alt.size and float(alt.max())>.93*score:
        return fail('ambiguous peak')
    def sub(profile):
        l,c,r=map(float,profile)
        return .5*(l-r)/(l-2*c+r) if 2*c>l+r else 0.
    dx=-(x-margin+sub(match[y,x-1:x+2]))*px
    dy=-(y-margin+sub(match[y-1:y+2,x]))*px
    disagreement=math.hypot(a.x+dx-b.x,a.y+dy-b.y)
    ok=math.hypot(dx,dy)<=.6*tol and disagreement<=max(2*px,.35*tol)
    return dict(ok=ok,why='matched' if ok else 'residual motion',ncc=score,
                dx_um=dx/UM,dy_um=dy/UM,disagreement_um=disagreement/UM)


def column_prior(info, task):
    """Validate current-run evidence before skipping a coarse focus sweep.
    A small least-squares residual alone also describes a constant response.
    Return the focus offset from stage WD in micrometres.
    """
    spec={'track-crack':'asic','track-short':'asic','gap-particle':'soimems'}.get(task)
    if not spec or not isinstance(info,dict) or info.get('ok') is not True or info.get('spec')!=spec:
        return None
    try:
        f0,ax,ay,w,rms,sx,sy=(float(info[k]) for k in ('f0','ax','ay','w','rms','stigX','stigY'))
        e=np.asarray(info['energies'],dtype=float)
    except (TypeError,ValueError,KeyError,OverflowError):
        return None
    if (e.shape!=(14,4) or not np.isfinite(e).all() or np.any(e<0)
        or not np.isfinite([f0,ax,ay,w,rms,sx,sy]).all()
        or not (0<=rms<.2 and abs(f0)<60 and 8<=w<=140 and
                max(abs(ax),abs(ay))<=1.02 and max(abs(sx),abs(sy))<=1)):
        return None
    if 'centre' in info and (not isinstance(info['centre'],dict) or info['centre'].get('ok') is not True):
        return None
    if max(abs(ax),abs(ay))>=.8 or w in (8.,140.):
        # V9 stores the *coarse* width even when a fine scan converged.
        # Require two well constrained fits, allowing for rounding to 0.1 um.
        try:
            fine=np.asarray(info.get('second'),dtype=float)
        except (TypeError,ValueError,OverflowError):
            return None
        if (fine.ndim!=2 or fine.shape[1]!=3 or len(fine)<2 or not np.isfinite(fine).all()
            or not np.all((np.abs(fine[-2:,0]-fine[-2:,1])<=5)&(np.max(abs(fine[-2:,:2]),axis=1)<30)
                          &(fine[-2:,2]>8)&(fine[-2:,2]<140))):
            return None
    for bank in (e[1 if spec=='soimems' else 0:7,:2],e[7:,2:]):
        peak=bank.max(axis=0)
        if np.any(peak<=1e-12) or np.any(np.ptp(bank,axis=0)<.08*peak):
            return None
        # V7 acquires 0, -90, +90, -60, +60, -30, +30 um, skipping
        # the first point on the first comb scan. Strong astigmatism can
        # put the two directional peaks at opposite ends of the sweep.
        offs=np.array([0,-90,90,-60,60,-30,30])[-len(bank):]
        sorted_bank=bank[np.argsort(offs)]
        peaks=sorted_bank.argmax(axis=0)
        interior=np.any(sorted_bank[1:-1].max(0)>sorted_bank[[0,-1]].max(0))
        opposite=set(peaks)=={0,len(bank)-1}
        if not (interior or opposite):
            return None
    return f0-88.


def reuse_axes(info):
    return (info.get('sure') is True and info.get('spec')=='asic'
            and info.get('ok') is True and (info.get('centre') or {}).get('ok') is True
            and info.get('settled')==['stigX','stigY'] and 0<=info.get('rms',1)<.12
            and not info.get('lost_scans') and not (info.get('drift') or {}).get('direction')
            and max(abs(info.get('ax',1)),abs(info.get('ay',1)))<.75
            and len(info.get('print',[]))==2 and all(.85<=x<=1.15 for x in info['print']))


class Agent:
    def __init__(self,session,task,out=None,locked=(),seconds=600,writes=150):
        if task not in TASKS:
            raise ValueError('Unknown task')
        self.s,self.task,self.out=session,task,out
        self.locked=set(locked)
        self.deadline=min(600,seconds)
        self.cap=min(150,writes)
        self.start=time.monotonic()
        self.n=self.frames=0
        self.trace=[]
        self.reg={}
        self.refocused=False
        self.c={}
        self.bad_tiles=0
        self.last_frame=None
        self.repairs=0
        self.wire_check=False
        self.calibrated=False

    def event(self,mode,**info):
        self.trace.append(dict(mode=mode,write=self.n,frame=self.frames,**info))

    def budget(self,reserve=1):
        state=self.s.state()
        r=state.get('run') or {}
        if getattr(self.s,'challenge',None) and not {'time_used','actions_used','attempts_used'}<=r.keys():
            raise Stop('Missing server budget')
        t=float(r.get('time_used',time.monotonic()-self.start))
        self.n=max(self.n,int(r.get('actions_used',0)))
        if r.get('attempts_used',0) or state.get('readouts',{}).get('touchAlarm'):
            raise Stop('Attempt already used or touch alarm')
        if not 0<=t<self.deadline-3 or self.n+reserve>self.cap:
            raise Stop('Budget reserve')
        return state

    def write(self,**controls):
        missing=set(controls)-set(self.c)
        if missing or self.locked.intersection(controls):
            raise Stop('Unknown or locked control')
        if self.n%4==0:
            self.budget(2)
        if self.n+2>self.cap:
            raise Stop('Action reserve')
        if any(isinstance(q,(float,int)) and not math.isfinite(q) for q in controls.values()):
            raise Stop('Non-finite control')
        self.n+=1
        response=self.s.set(**controls)
        if not response.get('ok') or response.get('errors'):
            raise Stop('Instrument refused controls')
        applied=response.get('applied') or {}
        for k,v in controls.items():
            q=applied.get(k,v)
            if q!=v and not (isinstance(q,(int,float)) and isinstance(v,(int,float)) and math.isclose(q,v,rel_tol=.001,abs_tol=1e-10)):
                raise Stop('Control clamped: '+k)
        self.c.update(controls)

    def gun(self):
        """Fit log transmission per axis. Use a paired probe so the curvature may differ across devices."""
        if not {'gtX','gtY','gsX','gsY'}<=self.c.keys():
            return
        def read():
            return float(self.s.wait(.1)['readouts'].get('gunTransmission',1))
        start=best=read()
        for k in ('gtX','gtY','gsX','gsY'):
            if best>.965:
                break
            c=float(self.c[k])
            values=[(best,c)]
            for x in [max(-1,c-.12),min(1,c+.12)]:
                self.write(**{k:x})
                values.append((read(),x))
            m,a,b=[math.log(max(1e-9,z[0])) for z in values]
            d=a+b-2*m
            if d<-.0001:
                trial=float(np.clip(c+.06*(a-b)/d,-.9,.9))
                self.write(**{k:trial})
                values.append((read(),trial))
            best,x=max(values)
            if x!=self.c[k]:
                self.write(**{k:x})
        self.event('gun',before=start,after=best)
        if best<.15:
            raise Stop('Weak gun transmission')

    def shot(self,x,y,mag,phase='search',**kw):
        x,y=float(np.clip(x,-.0006,.0006)),float(np.clip(y,-.0006,.0006))
        self.write(stageX=x,stageY=y,mag=float(mag),**kw)
        for _ in range(4):
            img,ro=self.s.acquire()
            self.frames+=1
            st=ro['stage']
            at=ro.get('placed',st)  # stage error without the change of charge drift since the command (column.Undrift)
            if ro.get('touchAlarm') or ro.get('scan',{}).get('frozen'):
                raise Stop('Frozen frame or touch alarm')
            if ro.get('gunTransmission',1)<.35:
                if self.repairs>=1:
                    raise Stop('Unstable gun')
                self.gun()
                self.repairs+=1
                continue
            if (abs(st.get('rot',0))+abs(st.get('tilt',0))+abs(ro.get('srot',0))<.0001
                and math.hypot(at['x']-x,at['y']-y)<max(.06*UM,.65*ro['pixel'])
                and abs(ro['mag']/mag-1)<.002 and ro.get('detector','bse')=='bse'
                and abs(ro['focus']-self.c['focus'])<.5*UM):
                break
        else:
            raise Stop('Stage or optics did not settle')
        if img.shape!=(768,1024) or img.dtype!=np.uint16 or not 0<ro['pixel']<1e-4:
            raise Stop('Invalid frame or pixel scale')
        self.event(phase,x=x,y=y,mag=mag,focus=ro['focus'],flag=bool(ro.get('charging')),drift_um=drift(ro))
        if self.out and (phase in ('overview','verify','measure','wire_focus','gap_focus')
                         or (phase=='search' and self.task in ('gap-particle','track-short','track-crack'))):
            cv2.imwrite(str(self.out/f'{self.frames:03d}_{phase}.png'),img)
        self.last_frame=img
        return img,ro

    def prepare(self):
        state=self.budget()
        self.c=state['controls'].copy()
        wd=float(state['readouts']['stage']['wd'])
        offset=91 if self.task.startswith('track') else 84
        # V7 passes Corrected to us. Zero is relative to the fitted stigmators.
        # Never infer a correction from the last focus left by another solver.
        if self.out and self.task in ('track-crack','track-short','gap-particle'):
            file=Path(self.out).parent/'column.json'
            if file.is_file():
                try:
                    info=json.loads(file.read_text())
                except (OSError,ValueError):
                    info=None
                prior=column_prior(info,self.task)
                if isinstance(info,dict) and info.get('ok') is True:
                    if prior is None:
                        raise Stop('Insufficient directional evidence for column correction')
                    # Accept relative zero from Corrected or absolute values from
                    # a runner that has already restored this exact calibration.
                    if not all(abs(float(self.c[k]))<1.e-6 for k in ('stigX','stigY')):
                        if not all(abs(float(self.c[k])-float(info[k]))<1.e-6 for k in ('stigX','stigY')):
                            raise Stop('Stigmators do not match this run')
                    offset=-prior
                    self.calibrated=True
                    # Reuse two settled axes on a clean chip only. The two zooms,
                    # image registration and finish.polish are still required.
                    if self.task=='track-short' and reuse_axes(info):
                        self.wire_check=True
                        self.event('reused_settled_axes')
                    self.event('column_prior',offset_um=prior,rms=info['rms'])
        particle=self.task.startswith('particle')
        init=dict(rot=0.,tilt=0.,srot=0.,bsX=0.,bsY=0.,reduced=False,res='1024x768',
                  stageX=0.,stageY=0.,dwell=1e-6,mag=100.,focus=wd-offset*UM,stigX=0.,stigY=0.,
                  detector='bse',hv=5500.,spot=5,contrast=55. if particle else 65.,
                  brightness=12. if particle else 31.,fastMove=False,tvScan=False)
        if self.calibrated:
            # Leave both hardware settings intact, including sub-unit rounding.
            init.pop('stigX')
            init.pop('stigY')
        switch=self.c.get('detector')!='bse'
        if getattr(self.s,'challenge',None) and not set(init).difference(('fastMove','tvScan'))<=self.c.keys():
            raise Stop('Incomplete instrument controls')
        self.write(**{k:v for k,v in init.items() if k in self.c})
        self.gun()
        if switch and not getattr(getattr(self.s,'client',None),'settles_detector',False):
            self.s.acquire()
            self.frames+=1
        current=self.s.get()
        for k in ('bsX','bsY','srot','rot','tilt','reduced','tvScan','res','hv','spot'):
            if k in self.c and current.get(k)!=self.c[k]:
                raise Stop('Readback mismatch: '+k)
        for i in range(4):
            im,ro=self.shot(0,0,100,'overview')
            a,b=np.percentile(im,(2,99.8))/65535
            if valid(im) and b-a>.14 and np.mean(im>65400)<.18:
                break
            if i==3:
                raise Stop('Overview too dark, flat or saturated')
            c=self.c['contrast']+(-10 if b-a>.72 else 9)
            self.write(contrast=float(np.clip(c,10,90)),brightness=float(np.clip(self.c['brightness']+45*(.44-(a+b)/2),-45,48)))
        return im,ro

    def focus(self,x,y,mag,fine=False,lattice=False,walk=None):
        home=self.c['focus']
        def score(index,**kwargs):
            xx,yy=walk(index) if walk else (x,y)
            a,ro=self.shot(xx,yy,mag,'focus',**kwargs)
            if not valid(a):
                return 0.
            if lattice:
                return cone.lattice_contrast(a[160:608,240:784],ro['pixel'])[0]
            if self.task.startswith('track'):
                # Isolated noise and field boundaries can dominate a 2-D sharpness score.
                return line_score(a,int(self.task=='track-short'))
            if self.task=='gap-particle':
                profile=a[100:668,160:864].mean(axis=1)
                return float(np.std(np.diff(cv2.GaussianBlur(profile,(1,5),1).ravel())))
            return quality(a[110:658,140:884])
        step=4 if fine else 18 if lattice else 23
        off=np.arange(-2 if fine else -5,3 if fine else 6)*step
        rates=[score(i,focus=float(home+v*UM)) for i,v in enumerate(off)]
        peak,amp=midpoint(off,rates) if lattice and not fine else (off[np.argmax(rates)],0.)
        if max(rates)<1e-7:
            self.write(focus=home)
            return False
        i=int(np.argmax(rates))
        if amp<=0 and 0<i<len(off)-1:
            a,b,c=rates[i-1:i+2]
            if 2*b>a+c:
                peak+=float(.5*step*(c-a)/(2*b-a-c))
        if max(rates)<1.03*np.median(rates) or abs(peak)==max(off):
            peak=0.
        self.write(focus=float(home+peak*UM))
        self.event('focus_fit',delta_um=float(peak),amplitude=float(amp),peak=float(max(rates)))
        if lattice and amp>.05:
            ring=[(0.,0.)]+[(amp*math.cos(a),amp*math.sin(a)) for a in np.arange(10)*math.pi/5]
            power=[score(i,stigX=float(u),stigY=float(v)) for i,(u,v) in enumerate(ring)]
            u,v=ring[int(np.argmax(power))]
            self.write(stigX=float(u),stigY=float(v))
        self.refocused=True
        return True

    def angle(self):
        x0,y0,x1,y1=self.reg['test']
        x,y=(x0+x1)/2,(y0+y1)/2
        walk=lambda i:(x+(i%4-1.5)*6*UM,y+(i//4-1)*5*UM)
        self.focus(x,y,5000,lattice=True)
        self.focus(x,y,15000,fine=True,lattice=True,walk=walk)
        for h in (.075,.025):
            for name in ('stigX','stigY'):
                base=self.c[name]
                options=[float(base+j*h) for j in (0,-1,1)]
                powers=[]
                for i,value in enumerate(options):
                    im,r=self.shot(*walk(i+3),30000,'stig',**{name:value})
                    powers.append(cone.lattice_contrast(im[160:608,240:784],r['pixel'])[0] if valid(im) else 0.)
                self.write(**{name:options[int(np.argmax(powers))]})
        self.focus(x,y,30000,True,True,walk)
        estimates=[]
        for i in range(3):
            im,r=self.shot(*walk(i+8),30000,'measure')
            if not valid(im) or r.get('charging') or abs(r.get('hv',5500)-5500)>1:
                continue
            q,period=cone.lattice_contrast(im,r['pixel'])
            if q<.25 or not math.isfinite(period):
                continue
            m=cone.cone_angle(im,r['pixel'],period_m=period)
            if m.ok and math.isfinite(m.value) and 0<m.value<math.pi/2:
                estimates.append(float(m.value))
        self.event('angles',values=estimates)
        if len(estimates)<2 or np.ptp(estimates)>.12*np.median(estimates):
            raise Stop('No repeatable pillar measurement')
        return dict(value=float(np.median(estimates)))

    def route(self,im,ro):
        t=self.task
        if t.startswith('particle'):
            return search.centre_out(search.tiles(100,.0006)),100
        finder,names,mag=regions.TASKS[t]
        self.reg=regions.locate(finder,im,ro)
        if t=='track-short':
            # Bounds come from the 100x overview. Preserve a two-pixel margin
            # for edge defects, without entering the adjacent M4 band.
            x0,y0,x1,y1=self.reg['m3']
            pad=min(2*ro['pixel'],.8*max(0.,x0-self.reg['m4'][2]))
            self.reg['m3']=(x0-pad,y0,x1+pad,y1)
        tiles=[]
        for name in names:
            area=self.reg[name]
            for b in area if isinstance(area,list) else [area]:
                tiles.extend(regions.cover(b,mag,overlap=.10))
        return sorted(tiles,key=lambda p:math.hypot(*p)),mag

    def refine_gap(self,h):
        # Keep all samples on the same comb at one height, away from the grain.
        # Probing at a higher magnification makes the peak easier to resolve.
        boxes=self.reg['combs']
        x0,y0,x1,y1=min(boxes,key=lambda b:abs(.5*(b[0]+b[2])-h.x))
        x=h.x+(20 if h.x<(x0+x1)/2 else -20)*UM
        x=float(np.clip(x,x0+13*UM,x1-13*UM))
        y=float(np.clip(h.y,y0+13*UM,y1-13*UM))
        home=self.c['focus']
        samples={}
        # A dark gap can occupy most of a comb field. Use one common exposure
        # for the bracket and restore the verification exposure with the focus.
        brightness=self.c['brightness']
        def probe(step):
            im,_=self.shot(x,y,5000,'gap_focus',focus=float(home+step*8*UM),
                           brightness=min(48.,brightness+7.))
            samples[step]=line_score(im,1)
        for step in (-2,-1,0,1,2):
            probe(step)
        # Extend a rising edge only. Limit the extra cost to three frames
        # and never extrapolate a peak or accept a flat curve.
        edge=max(samples,key=samples.get)
        if (self.calibrated and abs(edge)==2 and min(samples.values())>0
            and samples[edge]>1.08*np.median(list(samples.values()))):
            direction=edge//2
            for step in (3,4,5):
                next_step=direction*step
                probe(next_step)
                if samples[next_step]<=samples[next_step-direction]:
                    break
        steps=sorted(samples)
        scores=[samples[k] for k in steps]
        offsets=[k*8 for k in steps]
        i=int(np.argmax(scores))
        if (not np.isfinite(scores).all() or i in (0,len(scores)-1)
            or min(scores[i-1:i+2])<=0 or scores[i]<1.08*np.median(scores)
            or scores[i]<=max(scores[i-1],scores[i+1])):
            self.write(focus=home,brightness=brightness)
            self.event('unresolved_gap_focus',scores=scores,offsets_um=offsets)
            raise Stop('No repeatable comb focus')
        a,b,c=scores[i-1:i+2]
        delta=offsets[i]+4*(c-a)/max(1e-8,2*b-a-c)
        # A comb constrains only one direction. Its peak can be a line focus.
        # Weight the two-axis reference twice as much as the single local axis.
        applied=delta/3 if self.calibrated else delta
        self.event('gap_peak',delta_um=delta,applied_um=applied,scores=scores,offsets_um=offsets)
        self.write(focus=float(home+applied*UM),brightness=brightness)

    def verify(self,h):
        t=self.task
        particle=t.startswith('particle')
        mag={'pad-crack':1400,'track-crack':4400,'track-short':6500,'gap-particle':3800}.get(
            t, 2150 if particle else round(float(np.clip(.127/1024*200/h.size,550,2300))))
        if (mag>=1300 or t in LOC and mag>535) and not self.refocused:
            if not self.calibrated and not self.focus(h.x,h.y,mag):
                return None
            if t=='gap-particle':
                self.refine_gap(h)
                self.refocused=True
        if t.startswith('track') and not self.wire_check:
            # A peak on a parallel grating cannot exclude a line focus. Check the
            # perpendicular wire band as well, on fresh fields.
            centres=[]
            home=self.c['focus']
            for name in ('m3','m4'):
                x0,y0,x1,y1=self.reg[name]
                offsets=np.arange(-2,3)*6.
                scores=[]
                for j,delta in enumerate(offsets):
                    im,ro=self.shot((x0+x1)/2,y0+(y1-y0)*(j+1)/6,5300,'wire_focus',focus=home+float(delta)*UM)
                    scores.append(line_score(im,int(name=='m3')))
                i=int(np.argmax(scores))
                self.event('wire_curve',axis=name,home_um=home/UM,scores=scores)
                if i in (0,4) or min(scores[i-1:i+2])<=0 or scores[i]<1.08*np.median(scores):
                    self.write(focus=home)
                    self.event('unresolved_wire_focus',axis=name)
                    raise Stop('No repeatable wire focus')
                a,b,c=scores[i-1:i+2]
                centres.append(float(offsets[i]+3*(c-a)/max(1e-8,2*b-a-c)))
            self.event('wire_peaks',offsets_um=centres)
            if abs(centres[0]-centres[1])>9:
                self.write(focus=home)
                raise Stop('Wire focus disagreement. Recalibration required')
            self.write(focus=float(home+np.mean(centres)*UM))
            self.wire_check=True
        if particle and self.last_frame is not None and np.mean(self.last_frame[300:468,420:604]>65400)>.045:
            self.write(contrast=47.,brightness=2.)
        tol=LOC.get(t,1.5)*UM
        proof=[]
        reference=None
        current=h
        for i in range(3):
            m=mag if i==0 else round(mag*.91) if i==1 else mag
            if self.calibrated and t=='track-short' and proof:
                # Verify at a wider field when the initial span allows it.
                # Aim for 22 px, independently require >=15 px on the new image.
                m=int(np.clip(math.ceil(22*.127/(1024*proof[0].size)),3500,mag))
                if m==mag:
                    m=round(.94*mag)
            img,ro=self.shot(current.x,current.y,m,'verify')
            if not valid(img):
                return None
            d=drift(ro)
            if (d is not None and d>.8*tol/UM) or (ro.get('charging') and d is None):
                self.event('unsafe_drift',reported_um=d)
                return None
            hits=candidates(t,img,ro,self.reg,True)
            near=[g for g in hits if g.distance(current)<(max(2*tol,1.6*UM) if i==0 else .85*tol)
                  and g.size/ro['pixel']>=15 and g.strength>=(.78 if particle else 8 if t.startswith('track') else 4.5)]
            if not near:
                return None
            g=min(near,key=lambda v:(v.source!=current.source,v.distance(current)))
            if proof and g.source==proof[-1].source and abs(g.size/proof[-1].size-1)>(.04 if t in MEAS else .6):
                return None
            if t in MEAS and len(proof) and abs(g.size/proof[0].size-1)>MEAS[t]*.8:
                return None
            proof.append(g)
            current=g
            self.event('proof',x=g.x,y=g.y,size=g.size,strength=g.strength,source=g.source)
            if len(proof)>=2:
                if t in MEAS:
                    return dict(value=float(np.median([p.size for p in proof])))
                if math.hypot(g.x-ro['stage']['x'],g.y-ro['stage']['y'])<.8*tol:
                    if reference is not None:
                        result=register_target(t,reference,(img,ro,g))
                        self.event('registration',**result)
                        if not result['ok']:
                            return None
                        # Project the earlier hit to this frame before averaging.
                        # The stage already includes any column.Undrift offset.
                        prev=reference[2]
                        return dict(x=float((g.x+prev.x+result['dx_um']*UM)/2),
                                    y=float((g.y+prev.y+result['dy_um']*UM)/2))
                    return dict(x=float(g.x),y=float(g.y))
            if t in ('track-short','track-crack','gap-particle') and reference is None:
                reference=(img.copy(),ro,g)
        return None

    def solve(self):
        img,ro=self.prepare()
        tiles,mag=self.route(img,ro)
        if self.task=='cone-angle':
            return self.angle()
        if self.task.startswith('track') and not self.calibrated:
            x0,y0,x1,y1=self.reg['m4' if self.task=='track-crack' else 'm3']
            # Use different patches of the same wire orientation at each focus step.
            self.focus((x0+x1)/2,(y0+y1)/2,3300,
                       walk=lambda i:((x0+x1)/2,y0+(i+.7)*(y1-y0)/11.4))
        queue=[]
        tried=[]
        self.event('plan',tiles=len(tiles),mag=mag)
        while tiles or queue:
            track=self.task.startswith('track')
            priority=queue and (queue[0][0]>=(3.2 if track else 1.) or (not track and len(tiles)%4==0))
            # A paired M3 bridge can move to verification before visiting all tiles.
            # A miss resumes the remaining search. Two actual zooms are still mandatory.
            paired = self.task=='track-short' and queue and queue[0][0]>=100
            if queue and (not tiles or paired or (self.task not in ('gap-particle','track-short') and priority)):
                _,h=queue.pop(0)
                if any(h.distance(g)<max(.6*UM,.4*h.size) for g in tried):
                    continue
                if len(tried)>=6:
                    break
                tried.append(h)
                ans=self.verify(h)
                if ans:
                    self.budget()
                    return ans
                continue
            x,y=tiles.pop(0)
            frame,r=self.shot(x,y,mag)
            if not valid(frame):
                self.bad_tiles+=1
                continue
            hits=candidates(self.task,frame,r,self.reg)
            partners = []
            if hits and self.task=='track-short' and self.calibrated and not r.get('charging'):
                from lab.policies.jie_nj import short_peaks
                for point in short_peaks(frame,r['pixel'],1.2*UM,18.,8.):
                    partners.append(defects.stage(point.u,point.v,r))
            for g in hits[:3]:
                if g.source=='survey':
                    rank=g.strength/.5*math.exp(-abs(math.log(g.size/6.7e-6))*.7)
                else:
                    rank=g.strength/(9 if self.task.startswith('track') else 12)
                # Never promote a DoG-only peak. Require a second method at the same location.
                if partners and g.strength>=12 and any(math.hypot(g.x-u,g.y-v)<.55*UM for u,v in partners):
                    self.event('paired_bridge',x=g.x,y=g.y)
                    rank+=100
                queue.append((rank,g))
            queue.sort(key=lambda z:-z[0])
            self.event('candidates',n=len(hits),best=hits[0].strength if hits else None)
        raise Stop(f'No repeatable target ({len(tried)} candidates tested, {self.bad_tiles} unusable fields)')
