"""Geometry, interface and archived detector regression checks."""
import csv
import json
import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from sem_defect_hunt.v5.experts import Candidate
from sem_defect_hunt.v6 import audit_circuits, circuits

ARCHIVE = Path(os.environ.get("SEM_V6_ARCHIVE", ROOT.parent/'v3/hunt_ui/release'))


class TestCircuitChecks(unittest.TestCase):
    def test_no_evidence(self):
        blank = np.zeros((73, 90), np.uint8)
        for task in circuits.TASKS:
            self.assertEqual(circuits.propose(blank, .06, task), [])
            check = circuits.verify(blank, .06, task, 47, 37)
            self.assertFalse(check['accepted'])
            self.assertTrue(check['reason'])
            json.dumps(check, allow_nan=False)

    def test_invalid_calibration_or_format(self):
        blank = np.zeros((64, 64), np.uint8)
        for pitch in (np.nan, np.inf, -1, 0):
            with self.assertRaises(ValueError):
                circuits.propose(blank, pitch, 'open_track')
        with self.assertRaises(ValueError):
            circuits.propose(blank[:, :, None], .01, 'cracked_pad')
        with self.assertRaises(ValueError):
            circuits.propose(blank, .01, 'undefined')
        with self.assertRaises(ValueError):
            circuits.verify(blank, .01, 'cracked_pad', np.nan, 30)

    def test_distant_proposal_cannot_replace_target(self):
        a = np.zeros((64, 64), np.uint8)
        unrelated = circuits._finding(52, 60, .99, 'unrelated', 5, True)
        incomplete = circuits._finding(18, 26, .99, 'partial edge', 4, False)
        with patch.object(circuits, '_search', return_value=[unrelated, incomplete]):
            self.assertFalse(circuits.verify(a, .05, 'open_track', 18, 26)['accepted'])
            self.assertFalse(circuits.verify(a, .05, 'open_track', 40, 15)['accepted'])
            result = circuits.verify(a, .05, 'open_track', 51, 60)
            self.assertTrue(result['accepted'])
            self.assertEqual((result['x'], result['y']), (52, 60))

    def test_control_excludes_entire_context_box(self):
        for left, right in ((12, 50), (2, 4), (62, 96), (3, 94)):
            i, j = audit_circuits.control_x(dict(crop_left=left, crop_right=right), 100)
            self.assertTrue(0 <= i < j <= 100)
            self.assertTrue(j <= left or i >= right)

    @unittest.skipUnless((ARCHIVE/'manifest.csv').is_file(),
                         'Optional native archive unavailable, set SEM_V6_ARCHIVE')
    def test_native_train_rasters(self):
        seen = set()
        with (ARCHIVE/'manifest.csv').open(encoding='utf-8-sig') as fp:
            for row in csv.DictReader(fp):
                index = int(row['task'])
                if row['split'] != 'train' or index in seen or index not in audit_circuits.TASKS:
                    continue
                seen.add(index)
                with self.subTest(index=index):
                    raw = cv2.imread(str(ARCHIVE/row['full_frame']), cv2.IMREAD_UNCHANGED)
                    a = (raw >> 8).astype(np.uint8)
                    pitch = float(row['effective_pixel_um'])
                    task = audit_circuits.TASKS[index]
                    proposals = circuits.propose(a, pitch, task)
                    self.assertTrue(proposals)
                    self.assertEqual(proposals, circuits.propose(raw, pitch, task))
                    self.assertTrue(all(isinstance(v,Candidate) and 0 <= v.score <= 1
                                        for v in proposals))
                    self.assertEqual(proposals, sorted(proposals,key=lambda q:-q.score))
                    top = proposals[0]
                    check = circuits.verify(a, pitch, task, top.x, top.y)
                    self.assertTrue(check['accepted'])
                    error = pitch*math.hypot(top.x+.5-float(row['center_x_px']),
                                             top.y+.5-float(row['center_y_px']))
                    self.assertLessEqual(error, audit_circuits.TOLERANCE_UM[index])
                    x0, x1 = audit_circuits.control_x(row, a.shape[1])
                    control = audit_circuits.inspect(circuits, a[:,x0:x1], pitch, task)
                    self.assertFalse(control['accepted'])
        self.assertEqual(seen, set(audit_circuits.TASKS))


if __name__ == '__main__':
    unittest.main()
