import unittest
from pathlib import Path
import numpy as np
from beam_fit import auxiliary_targets


class Pair(unittest.TestCase):
    names = ['taillight_l','taillight_r','brakelight_l','brakelight_r']

    def position(self,key):
        return np.array([500 if key.endswith('_r') else -500,-1850,120.])

    def test_paired_samples(self):
        lamps = dict(taillight_l=np.array([[-640.,-2000,180],[-590,-2100,190]]),
                     taillight_r=np.array([[590.,-2100,190],[640,-2000,180]]))
        result = auxiliary_targets(self,Path('gr86/detail'),lamps)
        self.assertEqual(set(result),set(self.names))
        np.testing.assert_allclose(result['taillight_l']*[-1,1,1],result['brakelight_r'])
        self.assertIn(result['brakelight_l'][1],[-1988,-2088])
        lamps['taillight_r'][:,0] += 300
        self.assertFalse(auxiliary_targets(self,Path('gr86/detail'),lamps))
        del lamps['taillight_l']
        self.assertFalse(auxiliary_targets(self,Path('gr86/detail'),lamps))
