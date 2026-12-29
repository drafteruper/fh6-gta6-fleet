import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from source_optics import bumper_reflectors

class Reflectors(unittest.TestCase):
    def simulate(self,shift=0,bridge=False,lower=0,donor=None):
        parts=[dict(name='taillight_'+s,file='taillight_'+s+'.glb',triangles=2) for s in 'lr']
        report={'parts':parts}
        def read(f):
            s=-1 if '_l.' in str(f) else 1
            pos=np.array([[.45,.22,2.02],[.67,.25,2.07],[.45,.25,2.02],
                          [.40,.38,2.02],[.76,.41,1.92],[.40,.41,2.02]])
            pos[:3,1]-=lower
            pos[:,0]*=s
            if s>0:pos[:3,0]+=shift
            if 'source' in str(f):pos=pos[3:]
            return {},dict(POSITION=pos),np.array([[0,1,2],[2 if bridge else 3,4,5]])
        with patch('pathlib.Path.glob',lambda p,k:[Path(k)]),patch('details.read',read),patch('details.save') as save:
            bumper_reflectors(report,Path('.'),donor)
            self.assertEqual(sum(p['triangles'] for p in parts),4)
            return save.call_count,parts
    def test_paired(self):
        calls,parts=self.simulate()
        self.assertEqual(calls,4)
        self.assertEqual([p['finish'] for p in parts[2:]],['plastic','plastic'])
    def test_asymmetric(self):
        self.assertEqual(self.simulate(.05)[0],0)
    def test_connected(self):
        self.assertEqual(self.simulate(bridge=True)[0],0)

    def test_deep_return_only_when_supported(self):
        self.assertEqual(self.simulate(lower=.14)[0],0)
        self.assertEqual(self.simulate(lower=.14,donor='zorrusso')[0],4)
