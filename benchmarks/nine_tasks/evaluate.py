"""End-to-end success includes the search decision, alarm gate, and geometric tolerance.
Each selected high-resolution tile is read out before evaluating against labels.
"""
from pathlib import Path
import json,sys,time,csv
import numpy as np,pandas as pd
from scenes import KIND,SCALE,TOL,TASKS,MEAS
from readout import measure
METHODS=['Classical','U-Net','JEPA + U-Net','JEPA navigation']
ALTS=['Raster 2','U-Net guide','Pretrained guide','JEPA first']
def cache(split,tag):
    return dict(np.load(f'work/{split}_{tag}.npz'))
def ensemble(split,tag):
    if tag=='cv' or '_' in tag:return cache(split,tag)
    out={}
    for s in [17,29,43]:
        for key,z in cache(split,f'{tag}_{s}').items():
            out[key]=out.get(key,0)+z.astype('f')/3.
    return out
def paths(pred,which,nav=None):
    s=pred['main_score'].reshape(-1,4)
    order=np.broadcast_to(np.arange(4),s.shape)
    n=4
    if which in ('JEPA navigation','JEPA first'):
        order=np.argsort(-nav['guide_score'].reshape(-1,4),axis=1,kind='stable')
        n=1 if which=='JEPA first' else 2
    if which in ('U-Net guide','Pretrained guide'):
        order=np.argsort(-pred['guide_score'].reshape(-1,4),axis=1,kind='stable');n=2
    if which=='Raster 2':n=2
    visit=order[:,:n];scores=np.take_along_axis(s,visit,axis=1)
    pick=visit[np.arange(len(s)),scores.argmax(1)]
    return visit,pick,scores.max(1)
def run(tag,opts,splits=('nullval','test','stress','blank','composite','control'),save=True):
    cut={};records=[]
    for split in splits:
        if split in ('composite','control') and not Path('work/'+split+'.npz').exists():continue
        data=np.load('work/'+split+'.npz')
        hi=data['hi']; ks=data['kind'];tg=data['target'][::4];seed=data['seed'][::4]
        truth=data['truth'];mask=data['mask']
        pred=ensemble(split,tag)
        nav=cache(split,'nav') if any(w in opts for w in ('JEPA navigation','JEPA first')) else None
        if tag in ['base','pre'] and save and split in ['test','stress','blank','composite','control']:
            np.savez('work/'+split+'_'+tag+'_avg.npz',main=pred['main'].round().astype('uint8'),main_score=pred['main_score'],second=pred.get('second',np.empty((0,96,96))).round().astype('uint8'),guide_score=pred['guide_score'])
        altindex=np.cumsum(ks==7)-1; memo={}
        for name in opts:
            visit,pick,score=paths(pred,name,nav)
            for k in np.unique(ks):
                ix=np.where(ks[::4]==k)[0]
                if split=='nullval':
                    # Independent blank calibration, selecting the 61st of 64 maxima.
                    cut[(name,int(k))]=np.sort(score[ix])[int(np.ceil(.95*len(ix)))-1]
                    continue
                gate=cut[(name,int(k))]
                tasks=np.where(np.asarray(KIND)==k)[0]
                for i in ix:
                    idx=i*4+pick[i]
                    if idx not in memo:
                        m2=pred['second'][altindex[idx]] if k==7 else None
                        memo[idx]=measure(hi[idx],pred['main'][idx],k,tag=='cv',m2)
                    x,y,val,m=memo[idx]
                    target=tg[i];chosen=pick[i]
                    active=target>=0
                    tix=i*4+max(target,0)
                    tx,ty,tv=truth[tix] if active else (np.nan,np.nan,np.nan)
                    dx=(x-tx+(chosen%2-target%2)*96)*SCALE[k]
                    dy=(y-ty+(chosen//2-target//2)*96)*SCALE[k]
                    err=np.hypot(dx,dy)
                    found=chosen==target
                    alarm=bool(score[i]>gate)
                    n=len(visit[i]);scans=1+n+int(k==7)
                    overlap=(2*(m&mask[tix].astype(bool)).sum()/max(1,m.sum()+mask[tix].sum())) if found else 0.
                    for task in tasks:
                        meas=task in MEAS
                        e=abs(val-tv)/tv if meas and active else err if not meas else np.nan
                        ok=bool(found and e<=TOL[task])
                        records.append(dict(method=name,split=split,task=task+1,name=TASKS[task],kind=k,seed=seed[i],scene=i,
                            order='-'.join(str(v+1) for v in visit[i]),tile=int(chosen+1),target_tile=int(target+1),
                            visited=int(target in visit[i]),first=int(target==visit[i,0]),correct_tile=int(found),alarm=int(alarm),
                            score=score[i],cut=gate,x=x,y=y,true_x=tx,true_y=ty,loc_um=err,
                            value=val if meas else np.nan,truth=tv if meas else np.nan,
                            units=('rad' if task==8 else 'um') if meas else 'xy_um',rel_pct=e*100 if meas else np.nan,
                            within=int(ok),success=int(ok and alarm),dice=overlap,scans=scans,actions=scans,sim_s=scans*1.3667676243889728))
        print(tag,split,len(records),flush=True)
    return pd.DataFrame(records)
def summary(rows):
    out=[]
    for (name,task,split),a in rows.groupby(['method','task','split']):
        chosen=a[a.correct_tile==1];m=task-1 in MEAS
        b=chosen.rel_pct if m else chosen.loc_um
        v=b.dropna()
        out.append(dict(method=name,task=task,name=TASKS[task-1],split=split,n=len(a),passes=int(a.success.sum()),success_pct=a.success.mean()*100,
        ungated_pct=a.within.mean()*100,visited_pct=a.visited.mean()*100,first_pct=a['first'].mean()*100,correct_pick_pct=a.correct_tile.mean()*100,
        alarm_pct=a.alarm.mean()*100,valid=len(v),err_unit='%' if m else 'um',median_err=v.median() if len(v) else np.nan,p90_err=v.quantile(.9) if len(v) else np.nan,
        dice=a.dice.mean(),scans=a.scans.mean(),actions=a.actions.mean(),sim_s=a.sim_s.mean()))
    return pd.DataFrame(out)
def intervals(a):
    gen=np.random.default_rng(3198);out=[]
    for split in ('test','stress'):
        z=a[a.split==split]
        for ti in range(10):
            x=z if ti==0 else z[z.task==ti]
            # Keep both particle endpoints paired and weight tasks equally.
            w=x.pivot(index=['kind','seed'],columns='method',values='success') if ti else x.groupby(['kind','seed','method']).success.sum().unstack()
            arr=w.values.reshape(-1,len(w)//x.kind.nunique(),len(w.columns)); cols=list(w.columns)
            for ma,mb in [(METHODS[1],METHODS[0]),(METHODS[2],METHODS[1]),(METHODS[3],METHODS[2]),(METHODS[3],ALTS[0]),(METHODS[3],ALTS[1]),(METHODS[3],ALTS[2])]:
                d=arr[:,:,cols.index(ma)]-arr[:,:,cols.index(mb)]
                r,c=d.shape
                vals=sum(row[gen.integers(0,c,(4000,c))].mean(1) for row in d)*100/(9 if ti==0 else 1)
                out.append([split,ti,ma,mb,100*(x[x.method==ma].success.mean()-x[x.method==mb].success.mean()),*np.percentile(vals,[2.5,97.5])])
    return pd.DataFrame(out,columns=['split','task','method_A','method_B','A_minus_B_pp','lo95','hi95'])
def main():
    Path('results').mkdir(exist_ok=True)
    res=[]
    for tag,opts in [('cv',[METHODS[0]]),('base',[METHODS[1],ALTS[1]]),('pre',METHODS[2:]+[ALTS[0],ALTS[2],ALTS[3]])]:
        z=run(tag,opts);res.append(z)
    a=pd.concat(res,ignore_index=True)
    a.to_csv('results/trials.csv',index=False,float_format='%.12g')
    summary(a).to_csv('results/summary.csv',index=False,float_format='%.6g')
    intervals(a).to_csv('results/paired.csv',index=False,float_format='%.6g')
    print(a.query('split=="test"').pivot_table(index='task',columns='method',values='success').to_string())
    print(a.groupby(['method','split']).success.mean())
    seeds=[]
    for tag in ('base','pre'):
        for s in (17,29,43):
            z=run(tag+'_'+str(s),[tag+'_'+str(s)],save=False)
            seeds.append(summary(z))
    pd.concat(seeds).to_csv('results/seeds.csv',index=False,float_format='%.6g')
if __name__=='__main__':main()
