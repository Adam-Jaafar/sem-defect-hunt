import unittest
import numpy as np
from evaluate import paths, METHODS
from scenes import field, KIND, TOL
from readout import slope
class BenchTests(unittest.TestCase):
    def test_disjoint_views(self):
        p={'main_score':np.array([10,2,1,4])}
        order,best,_=paths(p,METHODS[3],{'guide_score':np.array([1.,4.,2.,0])})
        self.assertEqual(order.tolist(),[[1,2]])
        self.assertEqual(best.tolist(),[1])
    def test_taper_units(self):
        angles=[]
        for tilt in [30,45]:
            _,_,m,_,m2,t=field(np.random.default_rng(27),7,True,False,True)
            angles.append(slope(m if tilt==30 else m2,tilt))
        self.assertLess(abs(np.mean(angles)/t[-1]-1),.1)
    def test_targets(self):
        self.assertEqual(KIND,[0,0,1,2,3,4,5,6,7])
        self.assertEqual(TOL.tolist(),[2,.04,1.5,.6,.6,3,.03,.45,.1])
        for k in range(8):
            for flag in (True,False):
                _,_,m,_,m2,t=field(np.random.default_rng(306),k,flag,False,True)
                self.assertEqual(bool(m.any()),flag)
                self.assertEqual(bool(m2.any()),flag)
                self.assertEqual(t[0]>=0,flag)
if __name__=='__main__':unittest.main()
