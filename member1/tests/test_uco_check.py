import unittest
from member1.cv.uco_check import check_sequence


class UCOCheck(unittest.TestCase):
    def test_knee_and_missing(self):
        def p(x,y):
            return dict(x=str(x),y=str(y),z='0')
        j=dict(l_hip=p(0,1),l_knee=p(0,0),l_ankle=p(1,0),angle=90)
        frames=[dict(joints=x) for x in [j,None,dict(j,angle=None),dict(j,l_hip=p(0,0))]]
        name,mask,errors=check_sequence(dict(side='left',body='lower',frames=frames))
        self.assertEqual(name,'left_knee')
        self.assertEqual(mask.tolist(),[True,False,False,False])
        self.assertEqual(errors.tolist(),[0])

    def test_absent_sequence(self):
        name,mask,errors=check_sequence(dict(side='right',body='upper',frames=None))
        self.assertEqual(name,'right_elbow')
        self.assertEqual((len(mask),len(errors)),(0,0))
