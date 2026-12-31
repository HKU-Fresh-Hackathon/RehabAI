import tempfile
import unittest
from pathlib import Path
import numpy as np
from member1.cv.pose_api import PoseStream, export
from member1.shared.pose_client import frames, repetition, skeleton


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.s = PoseStream('trial')
        self.p = np.random.default_rng(42).random((33,6))
        self.p[:,2] = .9

    def test_roundtrip(self):
        full = self.s.update(self.p,100,200,1)
        blank = self.s.update(None,100,200,1)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'poses.jsonl'
            export([full,blank],path)
            self.assertEqual(repetition(path,1),[full,blank])
            self.assertEqual(len(list(frames(path))),2)
        self.assertTrue(full['valid'])
        self.assertFalse(blank['valid'])
        self.assertEqual(skeleton(blank,50,100),({},[]))
        self.assertEqual(len(skeleton(full,50,100)[1]),12)

    def test_partial(self):
        self.p[14,2] = .1
        frame = self.s.update(self.p,100,200)
        pts,edges = skeleton(frame,50,100)
        self.assertNotIn('right_elbow',pts)
        self.assertEqual(len(edges),10)
        self.assertIsNone(frame['angles']['right_shoulder'])
        self.assertIsNotNone(frame['angles']['left_shoulder'])
        self.assertIsNone(frame['confidence'])
