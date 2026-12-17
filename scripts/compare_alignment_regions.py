"""Use fixed ROI positions for a diagnostic on the resist example."""
import numpy as np
import csv
from dataclasses import replace
from benchmark_alignment import ROOT, samples, SimulatedField
from sem_defect_hunt.image_control import optimize_sem, Settings, quality
def regions(i):
    return i, i[36:100,79:143], i[107:171,79:143]


def main():
    path = ROOT / "outputs" / "alignment"
    path.mkdir(parents=True, exist_ok=True)
    a=dict(samples())["resist_bridge"]
    cases=[]
    for seed in range(501,516):
        rng=np.random.default_rng(seed)
        noise=rng.uniform(.01,.035)
        start=Settings(.00990+rng.uniform(-220,220)*1e-6,float(rng.choice([-35.,0.,35.])),rng.uniform(30,80),*rng.uniform(-.18,.18,2))
        row={'seed':seed}
        for k,label in enumerate(['full','straight','gap']):
            sim=SimulatedField(a,seed,noise=noise)
            def capture(s):
                f=sim(s)
                return replace(f,image=regions(f.image)[k])
            out=optimize_sem(capture,start)
            if k==0:
                for col,arr in zip(('full_ratio','straight_ratio','gap_ratio'),regions(out.frame.image)):
                    row[col]=quality(arr).direction_ratio
            e=out.frame.actual
            row[label+'_frames']=out.frames_used
            row[label+'_focus_error_um']=abs(e.focus_m-sim.true_focus)*1e6
            row[label+'_stig_error']=np.hypot(e.stig_x,e.stig_y)
            row[label+'_result']=out.stigmation
            row[label+'_status']=out.status
        cases.append(row)
    with open((path / 'roi.csv'),"w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=cases[0].keys())
        w.writeheader()
        w.writerows(cases)
    from collections import Counter
    for k in row.keys():
        d=[r[k] for r in cases]
        print(k, np.round(np.median(d),5) if not isinstance(d[0],str) else Counter(d))
    for key in ['focus_error_um','stig_error']:
        print(key, 'better',sum(r['gap_'+key]<r['full_'+key] for r in cases),'worse',sum(r['gap_'+key]>r['full_'+key] for r in cases))


if __name__ == "__main__":
    main()
