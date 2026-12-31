import json
import unittest
from pathlib import Path
from member1.cv.pose_frame import validate

def sample(name='pose_example'):
    return json.loads((Path(__file__).resolve().parents[1]/'shared'/f'{name}.json').read_text())

class PoseTest(unittest.TestCase):
    def test_complete(self):
        f=sample()
        validate(f)
        self.assertTrue(f['valid'])
        self.assertAlmostEqual(f['timestamp'],179/30,places=5)

    def test_hidden(self):
        f=sample('pose_occluded')
        validate(f)
        self.assertIsNone(f['landmarks']['right_wrist'])
        self.assertIsNone(f['angles']['right_elbow'])
        f['valid']=True
        with self.assertRaises(ValueError):
            validate(f)

    def test_bad_values(self):
        for key,value in [('frame_id',0),('confidence',1),('timestamp',-1),('version','2')]:
            with self.assertRaises(ValueError):
                validate(dict(sample(),**{key:value}))
        for value in [True,float('nan'),181,-1]:
            f=sample()
            f['angles']['left_knee']=value
            with self.assertRaises(ValueError):
                validate(f)

    def test_visibility(self):
        f=sample()
        for point in f['landmarks'].values():
            point['visibility']=0.95
        f['landmarks']['left_elbow']['visibility']=0.7
        f['confidence']=0.7
        validate(f)
        f['confidence']=0.95
        with self.assertRaises(ValueError):
            validate(f)
