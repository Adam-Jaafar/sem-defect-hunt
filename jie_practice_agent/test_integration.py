"""Offline tests for optional practice assets and pre-measurement checks."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import practice_assets
from lab.policies import nj_cone, nj_particle
from lab.recog.cone_review import predict_if_sharp, wide_estimate
from lab.recog.core import Measurement

class ConeChecks(unittest.TestCase):
    def setUp(self):
        self.r = r = object.__new__(nj_cone._Run)
        r.p = dict(nj_cone.DEFAULTS, angle_net='mock.pt')
        r.log = []
        r._net_frames = []
        r._ok_frames = []
        r.last_ro = r.c = dict(mag=30000, hv=5500, spot=5, detector='bse', charging=False)
        self.img = np.zeros((768,1024),np.uint8)
        self.samples = [(self.img, 40e-9, 661e-9)]*14
        self.guess = math.radians(5.2)
        self.formula = math.radians(5)

    def estimate(self, result, frames=None):
        self.net = Mock(return_value=(*result,.03))
        return predict_if_sharp(self.formula, self.samples if frames is None else frames,
                                self.r.p, self.r.log, self.net)

    def test_sharp_and_confident(self):
        self.assertEqual(self.estimate((self.guess,-1.5,8)),self.guess)
        self.assertEqual(len(self.net.call_args.args[1]),12)

    def test_formula_fallback(self):
        for invalid in [(self.guess,-.99,8),(self.guess,-math.inf,8),(self.guess,-2,0),
                        (math.nan,-2,6),(math.radians(11),-2,7)]:
            self.assertEqual(self.estimate(invalid), self.formula)
        self.assertEqual(predict_if_sharp(self.formula,self.samples,self.r.p,[],
                                          Mock(side_effect=ImportError())),self.formula)

    def test_never_rescue_missing_formula(self):
        self.formula = None
        self.assertIsNone(self.estimate((self.guess,-2,8)))
        self.net.assert_not_called()

    def test_bad_frames(self):
        for frame in [(self.img,66.9e-9,661e-9),(self.img.astype(np.uint16),40e-9,661e-9),
                      (self.img[:512],40e-9,661e-9)]:
            self.assertEqual(self.estimate((self.guess,-2,8),[frame]*12), self.formula)
            self.net.assert_not_called()

    def test_harmonics_rejected_before_fit(self):
        for pitch in (1442.8,1322.9):
            self.r._measure = Mock(return_value=Measurement(.12,.1,True,info=dict(period_m=pitch*1e-9,w1090_m=52e-9)))
            self.assertTrue(math.isnan(self.r._score_w(self.img,4e-9)))
        self.assertFalse(self.r._ok_frames)

    def test_charging(self):
        self.r._measure = Mock(return_value=Measurement(.12,.1,True,info=dict(period_m=661e-9,w1090_m=52e-9)))
        self.r.last_ro['charging']=True
        self.r._score_w(self.img,4e-9)
        self.assertFalse(self.r._net_frames)

class MaskChecks(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        self.r=object.__new__(nj_particle._Run)
        self.r.log=[]
        self.r.p=dict(nj_particle.DEFAULTS, survey_mag=150,
                      specimen_masks=dict(mems=str(self.root)+'::hunt_{det}_m300'))

    def identify(self,name='mems',score=.8):
        with patch('lab.recog.specimen.identify_specimen',return_value=(name,score,None)):
            return self.r._identify(np.zeros((10,10)),dict(stageX=0,stageY=0),'bse')

    def test_no_manifest(self):
        practice_assets.configure('particle-size',self.r.p,self.root)
        self.assertEqual(self.r.p['specimen_masks'],{})

    def test_malformed_manifest(self):
        for data in ['{}','invalid','{"warning":"offline"}']:
            (self.root/'meta.json').write_text(data)
            self.assertIsNone(self.identify())
            self.assertIn('mask_skipped',self.r.log[-1])

    def test_only_confident_mems(self):
        with patch.object(practice_assets,'check_atlas') as check:
            self.assertIsNone(self.identify('soimems',1.))
            self.assertIsNone(self.identify('mems',.333))
            check.assert_not_called()

    def test_full_grid(self):
        frames=[]
        for x in (-400,0,400):
            for y in (-450,-150,150,450):
                name=f'test_hunt_bse_m300_x{x}_y{y}.png'
                Image.new('L',(1024,768),128).save(self.root/name)
                frames.append(dict(file=name,controls=dict(tilt=0,rot=0,srot=0,stageX=x*1e-6,stageY=y*1e-6),
                                   readouts=dict(pixel=.127/300/1024)))
        (self.root/'meta.json').write_text(json.dumps(dict(frames=frames)))
        self.assertEqual(len(self.identify().tiles),12)
        (self.root/name).write_bytes(b'bad')
        self.assertIsNone(self.identify())


class WideAngleChecks(unittest.TestCase):
    def check_wide(self, vals=(11.75,12.33,11.98,12.15), width=63.7, network=(10.245,-2.,8,.01),
                   seconds=60, pitch=661e-9, frames=12):
        img=np.zeros((768,1024), np.uint8)
        samples=[(img,width*1e-9,661e-9)] * frames
        self.log=[]
        v, sigma, n, spread = network
        return wide_estimate(np.radians(vals),width,pitch,samples,dict(angle_net='mock'),self.log,seconds,
                             lambda *_:(math.radians(v),sigma,n,spread))

    def test_outside_training_range_stays_uncertain(self):
        import solvers
        ans=self.check_wide()
        self.assertAlmostEqual(math.degrees(ans),11.58,delta=.01)
        self.assertTrue(solvers.seen('cone-angle',self.log,ans))
        self.assertFalse(solvers.found('cone-angle',self.log,0,ans))
        self.assertFalse(solvers.seen('cone-angle',self.log+[dict(answer='prior')],ans))

    def test_dont_promote_synthetic_blur(self):
        import solvers
        for v in (8.21,9.919):
            ans=self.check_wide(network=(v,-1.9,8,.01))
            self.assertIsNotNone(ans)
            self.assertFalse(solvers.found('cone-angle',self.log,0,ans))

    def test_no_corroboration(self):
        for kw in [dict(vals=[12]),dict(vals=[10.1,15.1]),dict(width=45),dict(width=100),
                   dict(width=0),dict(width=math.nan),dict(vals=[12,math.nan]),
                   dict(vals=[10,10,11,11]),dict(pitch=0)]:
            with self.subTest(**kw):
                self.assertIsNone(self.check_wide(**kw))

    def test_network_is_diagnostic_only_above_range(self):
        ref=self.check_wide()
        for kw in [dict(seconds=29),dict(pitch=320e-9),dict(frames=5),
                   dict(network=(10.2,-1.,8,.01)),dict(network=(10.2,-2,8,.4)),
                   dict(network=(math.nan,-2,8,.01))]:
            with self.subTest(**kw):
                self.assertEqual(self.check_wide(**kw),ref)
                self.assertFalse(self.log[-1]['sure'])
        frames=[(np.zeros((768,1024),np.uint8),63.7e-9,661e-9)]*8
        vals=np.radians([11.75,12.33,11.98,12.15])
        for path,seconds in [('',60),('mock',29),('mock',60)]:
            net=Mock(side_effect=RuntimeError('unavailable'))
            self.assertEqual(wide_estimate(vals,63.7,661e-9,frames,dict(angle_net=path),[],seconds,net),ref)
            self.assertEqual(net.call_count,int(bool(path) and seconds>=30))

    def check_boundary(self, formula, width, network):
        # Inject measurements into the actual policy to exercise routing around 10 degrees.
        run=Mock()
        run.p=dict(nj_cone.DEFAULTS, angle_net='mock',refocus_points=0,stig_fine_points=0,
                   fine_points=0,measure_frames=8)
        run.pending,run.c,run.walk,run.log={},dict(mag=30000),None,[]
        run._box_of.return_value=None
        run._last_bracket=(np.array([]),np.array([]))
        run.lattice_bracket.return_value=(.01,1.)
        run.actions_left.return_value=100
        run.time_left.return_value=120
        run._walk_next.return_value={}
        run.frame.return_value=(np.zeros((768,1024),np.uint8),dict(pixel=4e-9))
        def read(img, px):
            angle=formula+(.05 if len(run._ok_frames)%2 else -.05)
            run._ok_frames.append((math.radians(angle),width*1e-9,661e-9))
            run._net_frames.append((img,width*1e-9,661e-9))
        run._score_w.side_effect=read
        with patch('lab.recog.cone_net.estimate',return_value=(math.radians(network),-2.,8,.01)):
            answer=nj_cone._Run.measure_area(run,0.,0.)
        self.log=run.log
        self.assertAlmostEqual(math.degrees(answer),(formula+.1785*width-.2752)/2)
        self.assertAlmostEqual(self.log[-1]['network_deg'],network)
        self.assertAlmostEqual(self.log[-1]['formula_deg'],formula)
        self.verify_runner(answer)

    def test_formula_10_2_width_55_network_9_6(self):
        self.check_boundary(10.2,55,9.6)

    def test_formula_10_5_width_57_network_9_8(self):
        self.check_boundary(10.5,57,9.8)

    def test_formula_11_width_57_4_network_10(self):
        self.check_boundary(11.,57.4,10.)

    def check_disagreement(self, formula, width, network):
        self.log=[]
        frames=[(np.zeros((768,1024),np.uint8),width*1e-9,661e-9)]*8
        v=math.radians(network)
        a=predict_if_sharp(math.radians(formula),frames,dict(angle_net='mock',clip_deg='4,10',w_max_nm=65),
                           self.log,lambda *_:(v,-2.26,8,.035))
        self.assertEqual(a,v)
        self.assertEqual(self.log[-1]['formula_rad'],math.radians(formula))
        self.assertEqual(self.log[-1]['angle_rad'],v)
        self.assertEqual(self.log[-1]['estimate_rad'],v)
        self.assertEqual(self.log[-1]['network'],'disagreement')
        self.verify_runner(a)

    def test_live_1407_disagreement(self):
        self.check_disagreement(4.88,28,4.14)

    def test_steady_disagreement_uses_network(self):
        self.check_disagreement(8.,46,7.1)

    def test_no_clipping_below_four_degrees(self):
        self.check_disagreement(4.6,28,3.9)

    def test_network_floor_is_inclusive(self):
        self.check_disagreement(4.6,28,3.6)

    def test_network_above_or_below_bounds_cannot_replace_formula(self):
        frames=[(np.zeros((768,1024),np.uint8),28e-9,661e-9)]*8
        p=dict(angle_net='mock',clip_deg='4,10',w_max_nm=65)
        f=math.radians(4.6)
        for v in (3.59999,10.00001):
            log=[]
            self.assertEqual(predict_if_sharp(f,frames,p,log,lambda *_:(math.radians(v),-2.,8,.01)),f)
            self.assertEqual(log[-1]['network'],'formula fallback')

    def test_runner_sends_a_single_uncertain_value(self):
        self.verify_runner(self.check_wide())

    def verify_runner(self,a):
        import test_practice as tp
        import solvers
        self.assertIs(self.log[-1]['sure'],False)
        self.assertTrue(solvers.seen('cone-angle',self.log,a))
        self.assertFalse(solvers.found('cone-angle',self.log,0,a))
        def guess(s,t,m,o,u,send):
            return send(sure=solvers.found(t,self.log,0,a),seen=solvers.seen(t,self.log,a),value=a)
        case=tp.Base()
        case.setUp()
        self.addCleanup(case.doCleanups)
        strict=Mock(side_effect=AssertionError('unexpected second solver'))
        with patch.dict(solvers.SOLVERS,nj=guess,strict=strict):
            server=tp.fake_server.Server(1)
            row=case.play(server,'cone-angle','auto','v')
        self.assertEqual(row['answer'],dict(value=a))
        self.assertIs(row['sure'],False)
        self.assertEqual(sum(path.endswith('/submit') for _,path in server.log),1)
        self.assertEqual(server.sessions,{})
        strict.assert_not_called()


class ParticleChecks(unittest.TestCase):
    def test_repeat_needs_clean_edges_and_new_scale(self):
        from solvers import repeated_size
        b=dict(edge_rays=.90,clipped=.01,edge_spread=.02)
        r=dict(ok=True, value=6.05e-6,mag=4000,bse=b)
        self.assertTrue(repeated_size(6e-6,0.,3000,r))
        for white,first_mag in [(.20,3000),(0.,4000),(0.,0)]:
            self.assertFalse(repeated_size(6e-6,white,first_mag,r))
        for q in [dict(ok=False),dict(value=6.2e-6),dict(bse=dict(b,edge_rays=.80)),
                  dict(bse=dict(b,clipped=.09)),dict(bse=dict(b,edge_spread=.03))]:
            self.assertFalse(repeated_size(6e-6,0.,3000,dict(r,**q)))


if __name__=='__main__':
    unittest.main()


