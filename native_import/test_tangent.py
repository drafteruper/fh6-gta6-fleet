import unittest
import numpy as np
from lens_fit import secondary

class EdgeTest(unittest.TestCase):
    def test_tangent(self):
        glass=np.array([[[0.,-2000.,0.],[5.,-2000.,5.],[0.,-2000.,10.]]])
        q=np.array([-.1,-2000.,5.])
        pt,method=secondary(q,glass,None,-1)
        self.assertEqual(method,'refitted')
        np.testing.assert_allclose(pt,[0.,-1998.,5.])
        self.assertEqual(secondary(q-[1,0,0],glass,None,-1)[1],'unresolved')
        self.assertEqual(secondary(q,glass,None,1)[1],'unresolved')
