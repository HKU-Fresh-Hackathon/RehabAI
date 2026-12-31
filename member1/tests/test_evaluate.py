import unittest
import numpy as np
from member1.cv.evaluate import angle_stats, dist2d, point_stats


class ScoreTests(unittest.TestCase):
    def test_missing_is_not_zero_error(self):
        e=np.array([-3.,4.,np.nan])
        stats=angle_stats(e,e)
        self.assertEqual(stats['mae_deg'],3.5)
        self.assertEqual(stats['rmse_deg'],3.536)
        self.assertEqual(stats['angle_coverage_pct'],66.67)
        self.assertEqual(angle_stats(e[2:],e[2:])['mae_deg'],'')

    def test_pck_threshold_missing_outside(self):
        gt=np.full((1,12,2),20.)
        gt[0,[3,9],1]=120
        gt[0,11,0]=-1
        pred=gt.copy()
        pred[0,0,0]+=20
        pred[0,1,0]+=21
        pred[0,2]=np.nan
        stats=point_stats(*dist2d(gt,pred,200,200))
        self.assertEqual(stats['points'],11)
        self.assertEqual(stats['visible'],10)
        self.assertEqual(stats['pck20_pct'],81.82)
        self.assertEqual(stats['pck20_visible_pct'],90.)

    def test_no_scale(self):
        gt=np.zeros((1,12,2))
        self.assertFalse(dist2d(gt,gt,100,100)[0].any())
