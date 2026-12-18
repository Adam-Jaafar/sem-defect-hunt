"""Edge cases for the extra track optimizations. No I/O outside this process."""
import json
import contextlib
import io
import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from lab.policies.nj_fsm import _Run
import run_scored as runner
import beam


class Top3(unittest.TestCase):
    def walk(self, xy):
        a = _Run.__new__(_Run)
        a.p = dict(candidate_boxes_um='-437,-392,-148,250',focus_walk_fields=1.)
        a._start_walk(*xy, 5000)
        return [a._walk_next() for _ in range(20)]

    def test_no_box_706(self):
        values = self.walk((-458e-6, 0))
        json.dumps(values, allow_nan=False)
        self.assertAlmostEqual(values[1]['stageY'], .75*.127/5000)
        self.assertEqual(values[0]['stageY'],0)

    def test_bounded_walk(self):
        for p in self.walk((-420e-6, 210e-6)):
            self.assertTrue(-148e-6 < p['stageY'] < 250e-6)

    def test_invalid_write_not_transmitted(self):
        a = _Run.__new__(_Run)
        a.s = Mock()
        a.pending = {'stageY':float('nan')}
        with self.assertRaises(ValueError):
            a.write('focus',focus=.01)
        a.s.set.assert_not_called()

    def simulated(self,dt=1):
        s = Mock()
        s.clock = {'mode':'simulated'}
        s.wait.return_value = {'readouts':dict(frameTime=dt,gunTransmission=.95)}
        s.image.return_value = 'new'
        s.get.return_value = {}
        s.acquire.return_value = ('normal',{})
        return s

    def test_two_new_images(self):
        s = self.simulated()
        s.image.side_effect = ['A','B']
        a = beam.Steady(s)
        self.assertEqual([a.acquire(focus_frame_time=1)[0] for _ in range(2)],['A','B'])
        self.assertEqual(s.wait.call_count,2)
        s.acquire.assert_not_called()
        s.wait.assert_called_with(1.05)

    def test_change_or_missing_duration(self):
        for t in [None, float('nan'), 0., 1.01]:
            s = self.simulated(t)
            self.assertEqual(beam.Steady(s).acquire(focus_frame_time=1)[0],'normal')
            s.image.assert_not_called()

    def test_not_simulated_or_first(self):
        for clock,dt in [('realtime',1),('simulated',None)]:
            s = self.simulated()
            s.clock['mode']=clock
            self.assertEqual(beam.Steady(s).acquire(focus_frame_time=dt)[0],'normal')
            s.wait.assert_not_called()

    def test_weak_beam_not_hidden(self):
        s = self.simulated()
        s.wait.return_value['readouts']['gunTransmission']=.01
        a = beam.Steady(s)
        a.acquire(focus_frame_time=1)
        self.assertTrue(a.weak_frame)

    def test_menu_preserves_numbers(self):
        for real in (True,False):
            f=io.StringIO()
            with contextlib.redirect_stdout(f):
                runner.show({t:dict(status='available',attempts_left=1) for t in runner.ORDER},real,[])
            tasks=[line.split()[:2] for line in f.getvalue().splitlines()[2:11]]
            order=list(range(1,10)) if real else [6,7,9,4,5,1,2,3,8]
            self.assertEqual(tasks,[[str(n),runner.ORDER[n-1]] for n in order])
