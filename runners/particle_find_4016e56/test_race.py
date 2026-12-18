"""No microscope or credentials required."""
import json, unittest, sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from lab.policies.jie_nj import short_peaks,clean_zoom,matching_zoom
from lab.policies import nj_fsm, nj_cone
import run_scored as runner
import solvers
sys.path.append(str(Path(__file__).resolve().parent/'strict'))
from strict import reuse_axes
config=json.loads((runner.HERE/'lab/data/live_params.json').read_text())
def params(t):return config['hunt-'+t]['params']

class Race(unittest.TestCase):
    def test_four_real_evidence(self):
        self.assertEqual(solvers.order('particle-find'),['nj','spot'])
        self.assertFalse(solvers.found('particle-find',[dict(ok=True),dict(measured_fallback=True)],0,None))
        self.assertTrue(solvers.found('particle-find',[dict(accepted_find=True)],0,None))
        self.assertFalse(solvers.seen('particle-find',[dict(measured_fallback=False)],None))
    def test_size_never_use_prior(self):
        self.assertFalse(solvers.seen('particle-size',[dict(final_mag=440),dict(fallback='d_expect')],7.5e-6))
    def test_crack_magnification(self):
        obj=SimpleNamespace(p={**nj_fsm.DEFAULTS,**params('track-crack')},task=SimpleNamespace(id='hunt-track-crack'))
        self.assertAlmostEqual(nj_fsm._Run.verify_mag(obj),6580.)
    def test_short_coordinates(self):
        y,x=np.indices((256,384))
        a=100*np.exp(-((x-169)**2+(y-154)**2)/55)+np.random.default_rng(1).normal(size=x.shape)
        a+=np.arange(len(y))[:,None]
        c=short_peaks(a,1e-7,1.2e-6,25,8)[0]
        self.assertAlmostEqual(c.dx_m,2.25e-6,delta=1e-7)
        self.assertAlmostEqual(c.dy_m,-2.65e-6,delta=1e-7)
    def test_short_no_structure(self):
        for a in (np.ones((128,256)),np.full((128,256),np.nan),np.tile(np.arange(128)[:,None],(1,256))):
            self.assertFalse(short_peaks(a,1e-7,1.2e-6,18,8))
    def test_short_unsafe_bypass(self):
        d=dict(spec='asic',ok=True,sure=True,centre=dict(ok=True),settled=['stigX','stigY'],rms=.05,ax=.2,ay=.31,print=[.96,1.05])
        self.assertTrue(reuse_axes(d))
        for bad in [dict(sure=False),dict(centre=None),dict(settled=['stigX']),dict(rms=.13),dict(ax=.9),
                    dict(lost_scans=[1]),dict(drift=dict(direction=[1,2])),dict(print=[1.4,.96])]:
            self.assertFalse(reuse_axes({**d,**bad}))
    def test_coat(self):
        for t in ('particle-find','track-crack','track-short'):self.assertEqual(runner.COAT[t],'c')
        self.assertNotIn('cone-angle',runner.COAT)
    def test_cone_does_not_cut_fine_sweep(self):
        p=params('cone-angle')
        self.assertTrue(p['adaptive_search'])
        self.assertFalse(p['adaptive_fine'])
        self.assertEqual(p['measure_frames'],3)
        self.assertFalse(solvers.seen('cone-angle',[dict(answer='prior')],.122))
    def test_cone_off_centre_peak(self):
        for peak in range(-4,5):
            a=nj_cone._Run._climb(lambda i:1-(i-peak)**2,4)
            self.assertEqual(max(a,key=a.get),peak)
    def test_two_sizes(self):
        a=dict(mag=690,value=9e-6,x=0,y=0)
        b=dict(a,mag=840,value=9.05e-6)
        self.assertTrue(matching_zoom(a,b))
        for bad in [None,a,dict(b,value=8.7e-6),dict(b,x=1e-6)]:
            self.assertFalse(matching_zoom(a,bad))
    def test_bse_rejects_bad_evidence(self):
        b=dict(ok=True,diameter=9e-6,touches=False,edge_ratio=.92,rays=.96,spread=.01,du=0,dv=0)
        y,x=np.indices((160,180))
        img=np.where((x-90)**2+(y-80)**2<24**2,48000,5900).astype(np.uint16)
        r=dict(stage=dict(x=0,y=0),detector='bse',charging=False,mag=800,pixel=.19e-6,gunTransmission=.96)
        def zoom(q=b,ro=r,a=img):return clean_zoom(q,a,800,.19e-6,ro)
        self.assertTrue(zoom())
        for bad in [dict(detector='etd'),dict(charging=True),dict(mag=600),dict(pixel=4e-7),dict(gunTransmission=.1),dict(stage={})]:
            self.assertIsNone(zoom(ro={**r,**bad}))
        for bad in [dict(ok=False),dict(touches=True),dict(du=12),dict(spread=.04),dict(diameter=5e-6),dict(rays=.4)]:
            self.assertIsNone(zoom(q={**b,**bad}))
        self.assertIsNone(zoom(a=np.full_like(img,65535)))
