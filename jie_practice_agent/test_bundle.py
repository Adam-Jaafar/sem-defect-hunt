"""Offline checks against the actual bundled files. No PyTorch import in the runner."""
import hashlib
import json
import subprocess
import unittest
from unittest.mock import patch
from pathlib import Path
import cv2
import numpy as np
import practice_assets
from lab.policies import nj_particle
from lab.recog.cone_review import predict_if_sharp
from lab.recog.reference import exclude_from_atlas

ROOT=Path(__file__).resolve().parent
GRID=ROOT/'shared/mems_s7_reference'


class SharedFiles(unittest.TestCase):
    def test_digests(self):
        files=json.loads((ROOT/'asset_hashes.json').read_text())
        self.assertEqual(len(files),40)
        for file,digest in files.items():
            if file.startswith('shared/mems_s7_reference/') and not GRID.exists():
                continue
            self.assertEqual(hashlib.sha256((ROOT/file).read_bytes()).hexdigest(),digest,file)

    @unittest.skipUnless(GRID.exists(),'optional MEMS pack absent')
    def test_grid(self):
        for det in ('etd','bse'):
            self.assertEqual(practice_assets.check_atlas(GRID,det),'derived-grid-v1')

    @unittest.skipUnless(GRID.exists(),'optional MEMS pack absent')
    def test_registration(self):
        a=cv2.imread(str(GRID/'038_m150_bse.png'),-1)
        self.assertTrue(practice_assets.registered(GRID,'bse',a,150))
        for shift in (3,15,50):
            self.assertFalse(practice_assets.registered(GRID,'bse',np.roll(a,shift,axis=1),150))

    def test_predictor_error_keeps_formula(self):
        frames=[(np.zeros((768,1024),dtype='uint8'),.04e-6,.7e-6)]*8
        p=dict(angle_net='dummy',w_max_nm=65,clip_deg='4,10')
        for failure in (subprocess.CalledProcessError(-6,'worker'),subprocess.TimeoutExpired('worker',20)):
            log=[]
            with patch('lab.recog.cone_net.estimate',side_effect=failure):
                self.assertEqual(predict_if_sharp(.12,frames,p,log),.12)
            self.assertEqual(log[-1]['network'],'unavailable')

    def test_no_forced_agreement_at_boundary(self):
        samples=[(np.zeros((768,1024),dtype='uint8'),.04e-6,.7e-6)]*12
        p=dict(angle_net='dummy',w_max_nm=65,clip_deg='4,10')
        for raw in [None, np.deg2rad(12.05), np.nan]:
            self.assertIsNone(predict_if_sharp(raw,samples,p,[],lambda *_:(np.deg2rad(10.245),-2.12,8,.004)))
        for v in (8.21,9.92):
            log=[]
            self.assertEqual(predict_if_sharp(.09219,samples,p,log,lambda *_:(np.deg2rad(v),-2,8,.01)),np.deg2rad(v))
            self.assertIs(log[-1]['sure'], False)
            self.assertEqual(log[-1]['network'], 'disagreement')
        self.assertEqual(predict_if_sharp(.09219,samples,p,[],lambda *_:(.11,-2,8,.2)),.09219)

    def test_onnx(self):
        from lab.recog.cone_net import predict
        a = np.random.default_rng(11).integers(0,255,(768,1024),dtype='uint8')
        out=predict([a])
        self.assertEqual(out.shape,(1,2))
        self.assertTrue(np.isfinite(out).all())

    @unittest.skipUnless(GRID.exists(),'optional MEMS pack absent')
    def test_mask_ranking(self):
        for task in ['particle-find','particle-size']:
            r=object.__new__(nj_particle._Run)
            p=json.loads((ROOT/'lab/data/live_params.json').read_text())['hunt-'+task]['params']
            practice_assets.configure(task,p)
            r.p={**nj_particle.DEFAULTS,**p}
            r.c={'stageX':0.,'stageY':0.}
            r.log=[]
            a=cv2.imread(str(GRID/'038_m150_bse.png'),-1).astype('float32')
            atlas=r._identify(a,r.c,'bse')
            self.assertEqual(len(atlas.tiles),12)
            px=.127/150/1024
            mask=exclude_from_atlas(atlas,(0.,0.),px)
            raw=r._find(a,{},px,None)
            ranked=r._find(a,{},px,mask)
            self.assertEqual([q[1:] for q in raw],[q[1:] for q in ranked])
            self.assertGreater(sum(q[0]['layout'] for q in ranked),0)
            self.assertIsNone(r._identify(np.roll(a,15,axis=1),r.c,'bse'))


if __name__=='__main__':
    unittest.main()
