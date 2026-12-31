import unittest
import numpy as np
from member1.cv.motion_features import measure, map_pose, METRICS, MP, JOINTS


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1,26,3))
        for k,s in [(7,1),(12,-1)]:
            self.x[0,k:k+3]=[[s,2,0],[2*s,2,0],[2*s,1,0]]
        for k,s in [(16,1),(21,-1)]:
            self.x[0,k:k+3]=[[s,1,0],[s,0,0],[s,-1,0]]

    def test_known(self):
        np.testing.assert_allclose(measure(self.x,1)[0],[180]*4+[90]*4+[0])
        self.x[:,[7,12],2]=1
        self.assertAlmostEqual(measure(self.x,1)[0,-1],45)

    def test_degenerate(self):
        self.assertTrue(np.isnan(measure(self.x*0,1)).all())
        self.x[:,9]=self.x[:,8]
        self.assertTrue(np.isnan(measure(self.x,1)[0,METRICS.index('left_elbow')]))

    def test_map_and_visibility(self):
        mp=np.zeros((1,33,3))
        vis=np.ones((1,33))
        for name,i in JOINTS.items():
            mp[:,MP[name]]=self.x[:,i]*[1,-1,1]
        np.testing.assert_allclose(measure(map_pose(mp,vis),-1),measure(self.x,1))
        vis[:,14]=.49
        absent=np.isnan(measure(map_pose(mp,vis),-1)[0])
        self.assertEqual(set(np.array(METRICS)[absent]),{'right_elbow','right_shoulder'})
