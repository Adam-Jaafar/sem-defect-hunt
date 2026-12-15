"""Offline checks for field order, limits, leakage and reporting."""
from pathlib import Path
import numpy as np,pandas as pd
from scenes import *
from evaluate import METHODS,ALTS,paths
def check():
    ids=set()
    for name in ('self','train','dev','test','stress','blank','nullval'):
        path=Path('work/'+name+'.npz')
        if not path.exists():continue
        a=np.load(path); keys=set(a['seed'])
        assert not ids.intersection(keys)
        ids.update(keys)
        if name not in ('train','self'):
            tg=a['target'].reshape(-1,4)
            assert (tg==tg[:,0:1]).all()
            assert np.array_equal(a['mask'].any((1,2)),a['target']==a['tile'])
            assert np.all(a['tile'].reshape(-1,4)==np.arange(4))
    p={'main_score':np.array([0,50,3,2])};g={'guide_score':np.array([1,0,3,2])}
    order,pick,_=paths(p,'JEPA navigation',g)
    assert order.tolist()==[[2,3]] and pick[0]==2
    for n in ['test','stress','blank','composite','control']:
        file=Path('work/'+n+'.npz')
        if file.exists():
            a=np.load(file)
            for tag in ('cv','nav','base_17','base_29','base_43','pre_17','pre_29','pre_43'):
                pn=Path('work/'+n+'_'+tag+'.npz')
                if pn.exists():
                    pred=np.load(pn)
                    assert len(pred['guide_score' if tag=='nav' else 'main_score'])==len(a['seed'])
    r=pd.read_csv('results/trials.csv')
    assert r.duplicated(['task','method','seed','split']).sum()==0
    assert (r.success==r.within*r.alarm).all()
    assert (r.success<=r.correct_tile).all() and (r.correct_tile<=r.visited).all()
    assert (r.actions==r.scans).all()
    assert (r[r.method==METHODS[3]].scans==(3+(r[r.method==METHODS[3]].task==9).astype(int))).all()
    assert (r[r.target_tile==0].success==0).all()
    assert (r.alarm==((r.score>r.cut).astype(int))).all()
    for task in range(1,10):
        q=r[r.task==task]
        assert len(q[(q.method==METHODS[0])&(q.split=='test')])==120
        x=q.rel_pct*.01 if task-1 in MEAS else q.loc_um
        assert ((q.correct_tile & (x<=TOL[task-1]))==q.within).all()
    print('Verified',len(r),'rows across',r.method.nunique(),'policies. Distinct seeds across generated splits.')
if __name__=='__main__':check()
