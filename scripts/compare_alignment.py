"""Compare fixed-field alignment methods using matched offline acquisitions."""
import csv
import numpy as np
from dataclasses import replace
from benchmark_alignment import ROOT, samples, SimulatedField
from sem_defect_hunt.provider_baseline import ColumnCalibrator
from sem_defect_hunt.image_control import optimize_sem, Settings
class Mock:
    def __init__(self,sim,start):
        self.sim=sim
        self.s=start
    def get(self):
        s=self.s
        return dict(focus=s.focus_m, contrast=s.contrast, brightness=s.brightness, stigX=s.stig_x, stigY=s.stig_y)
    def set(self,**changes):
        convert={'focus':'focus_m','contrast':'contrast','brightness':'brightness','stigX':'stig_x','stigY':'stig_y'}
        self.s=replace(self.s,**{convert[k]:v for k,v in changes.items() if k not in ('res','dwell')})
    def acquire(self):
        return self.sim(self.s).image, self.get()


def main():
    path = ROOT / "outputs" / "alignment"
    path.mkdir(parents=True, exist_ok=True)
    records=[]
    for name,f in samples():
        for seed in range(501,516):
            rng=np.random.default_rng(seed)
            noise=rng.uniform(.01,.035)
            s=Settings(.00990+rng.uniform(-220,220)*1e-6,float(rng.choice([-35.,0.,35.])),rng.uniform(30,80),*rng.uniform(-.18,.18,2))
            def sim(): return SimulatedField(f,seed,noise=noise)
            m=Mock(sim(),s)
            baseline=ColumnCalibrator().align_column(m,init_readouts=m.get())
            assert baseline.frames_used==m.sim.count
            trial=sim()
            alt=optimize_sem(trial,s)
            assert alt.frames_used==trial.count
            r={'field':name,'seed':seed,'main_frames':m.sim.count,'ours_frames':trial.count,'ours_mode':alt.stigmation}
            for k,v in [('start',s),('main',m.s),('ours',alt.frame.actual)]:
                r[k+'_focus_error_um']=abs(v.focus_m-.00990)*1e6
                r[k+'_stig_error']=np.hypot(v.stig_x,v.stig_y)
            records.append(r)
    with open((path / 'comparison.csv'),'w',newline='') as a:
        writer=csv.DictWriter(a,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for name in ['all','texture','cpu_aligned','mems_overview','resist_bridge']:
        rows=[r for r in records if name=='all' or r['field']==name]
        print(name, len(rows))
        for k in list(records[0])[2:]:
            if k=='ours_mode':continue
            print(k, np.round(np.percentile([r[k] for r in rows],[0,50,100]),4))
        for k in ['focus_error_um','stig_error']:
            print(k, 'ours lower',sum(r['ours_'+k]<r['main_'+k] for r in rows))


if __name__ == "__main__":
    main()
