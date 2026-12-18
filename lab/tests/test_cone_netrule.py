"""net_rule "nj" in nj_cone_jie: network when confident (nj_cone rule), else the formula."""
import math
import types
import unittest
from unittest import mock

import numpy as np

from lab.policies import nj_cone_jie
from lab.recog import cone_net_onnx


def run_with(est, frames=6, dtype=np.uint8):
    obj = types.SimpleNamespace(log=[], _net_frames=[(np.zeros((768, 1024), dtype), 1e-8, 5e-7)] * frames)
    p = {"angle_net": "x.onnx", "clip_deg": "4,10", "angle_net_max_logsig": -1.0}
    with mock.patch.object(cone_net_onnx, "estimate", return_value=est) as m:
        v = nj_cone_jie._Run._net_nj(obj, math.radians(6.14), p)
    return v, obj.log, m


class NetRule(unittest.TestCase):
    def test_confident_network_wins(self):   # live 15:36: log sigma -1.47, network 6.93 deg
        v, log, _ = run_with((math.radians(6.93), -1.47, 8, 0.023))
        self.assertAlmostEqual(math.degrees(v), 6.93, places=6)
        self.assertEqual(log[-1]["used"], "net")

    def test_unsure_network_keeps_formula(self):
        v, log, _ = run_with((math.radians(6.93), -0.8, 8, 0.05))
        self.assertAlmostEqual(math.degrees(v), 6.14, places=6)
        self.assertEqual(log[-1]["used"], "formula")

    def test_out_of_range_keeps_formula(self):
        v, _, _ = run_with((math.radians(11.0), -2.0, 8, 0.01))
        self.assertAlmostEqual(math.degrees(v), 6.14, places=6)

    def test_too_few_frames(self):
        v, log, m = run_with((math.radians(6.93), -2.0, 8, 0.01), frames=2)
        self.assertAlmostEqual(math.degrees(v), 6.14, places=6)
        m.assert_not_called()

    def test_uint16_frames_converted(self):
        _, _, m = run_with((math.radians(6.93), -2.0, 8, 0.01), dtype=np.uint16)
        self.assertTrue(all(f.dtype == np.uint8 for f in m.call_args[0][1]))

    def test_error_keeps_formula(self):
        obj = types.SimpleNamespace(log=[], _net_frames=[(np.zeros((768, 1024), np.uint8), 1e-8, 5e-7)] * 6)
        p = {"angle_net": "x.onnx", "clip_deg": "4,10"}
        with mock.patch.object(cone_net_onnx, "estimate", side_effect=RuntimeError("boom")):
            v = nj_cone_jie._Run._net_nj(obj, 0.1, p)
        self.assertEqual(v, 0.1)

    def test_declined_with_no_formula_is_none(self):   # net first: a declined network hands over to the wide branch
        obj = types.SimpleNamespace(log=[], _net_frames=[(np.zeros((768, 1024), np.uint8), 1e-8, 5e-7)] * 6)
        p = {"angle_net": "x.onnx", "clip_deg": "4,10", "angle_net_max_logsig": -1.0}
        with mock.patch.object(cone_net_onnx, "estimate", return_value=(math.radians(9.9), -0.5, 8, 0.1)):
            self.assertIsNone(nj_cone_jie._Run._net_nj(obj, None, p))

    def test_net_first_order_in_source(self):
        import inspect
        src = inspect.getsource(nj_cone_jie)
        self.assertLess(src.index("net = self._net_nj(None, p)"), src.index("guess = wide_estimate("))

    def test_lane_params_accepted_by_run(self):   # 16:15: run() raised "unknown nj_cone parameters ['net_rule']"
        params = {"angle_net": "x.onnx", "net_rule": "nj", "angle_net_max_logsig": -1.0}
        self.assertFalse(set(params) - set(nj_cone_jie.DEFAULTS))
        self.assertEqual(nj_cone_jie.DEFAULTS["net_rule"], "")   # off by default

    def test_nj_rule_has_no_charging_gate(self):   # review 16:55: the engine reports charging on every 30000x frame
        import inspect
        src = inspect.getsource(nj_cone_jie)
        self.assertIn('ro.get("charging") is False or self.p.get("net_rule") == "nj"', src)


if __name__ == "__main__":
    unittest.main()
