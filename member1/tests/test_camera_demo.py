import unittest
import numpy as np
from member1.cv.camera_demo import hint, overlay
from member1.cv.pose_api import PoseStream


class CameraTest(unittest.TestCase):
    def test_loss_and_reentry(self):
        stream=PoseStream('test')
        points=np.random.default_rng(1).random((33,6))
        points[:,2]=1
        image=np.zeros((360,640,3),np.uint8)
        for p,label in [(points,'Tracking'),(None,'No pose'),(points,'Tracking')]:
            packet=stream.update(p,640,360)
            self.assertIn(label,hint(packet))
            self.assertEqual(overlay(image,packet,30,15).shape,(540,1290,3))
        points[14,2]=0
        frame=stream.update(points,640,360)
        self.assertIn('11/12',hint(frame))
        self.assertIsNone(frame['angles']['right_shoulder'])
