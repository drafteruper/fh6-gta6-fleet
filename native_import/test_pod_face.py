import unittest
import numpy as np
from beam_fit import pod_face
class PodFaceTest(unittest.TestCase):
    def test_closed_and_raised(self):
        offset=pod_face(np.zeros(3),150.,100.)
        self.assertEqual(offset.shape,(127,3))
        self.assertEqual(len(np.unique(offset,axis=0)),127)
        np.testing.assert_allclose(offset.mean(0),[0,23,13],atol=1e-7)
        c=np.sqrt(.75)
        raised=offset@np.array([[1,0,0],[0,c,.5],[0,-.5,c]])
        self.assertTrue(np.isfinite(raised).all())
        self.assertLess(np.ptp(raised[:,1]),1e-6)
        self.assertLessEqual(np.ptp(raised[:,0]),150)
        self.assertLessEqual(np.ptp(raised[:,2]),100)
