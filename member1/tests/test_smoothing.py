import unittest
from member1.cv.smoothing import AngleFilter


class FilterTests(unittest.TestCase):
    def test_short_gap(self):
        f=AngleFilter()
        f.update(60)
        for x in (None,float('nan'),181):
            self.assertEqual(f.update(x),(None,'gap'))
        y,state=f.update(66)
        self.assertEqual(state,'resume')
        self.assertTrue(60<y<66)

    def test_lost_and_reentry(self):
        f=AngleFilter()
        self.assertEqual(f.update(None),(None,'lost'))
        f.update(10)
        for _ in range(4):
            self.assertIsNone(f.update(None)[0])
        self.assertEqual(f.update(None),(None,'lost'))
        self.assertEqual(f.update(135),(135,'reset'))

    def test_spike(self):
        f=AngleFilter()
        self.assertEqual([f.update(x)[0] for x in (45,45,150,45,45)],[45]*5)

    def test_motion(self):
        f=AngleFilter()
        for x in range(10,160,5):
            y,_=f.update(x)
        self.assertLess(abs(y-x),1)
