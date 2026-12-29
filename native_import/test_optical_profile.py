import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from optical_profile import FRONT, COMPACT, fit_metadata


class OpticalTest(unittest.TestCase):
    def test_profile_pair(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'test.zmt'
            def lamp(x):
                return np.array([x,2,.2,x,0,1,0,0,0,0,1,0],'<f4').tobytes()+FRONT+bytes.fromhex('a0e95788')+bytes(4)
            a,b=lamp(-.6),lamp(.6)
            for data in [a, a+a, a+lamp(.8), a+b]:
                p.write_bytes(data)
                fit_metadata(p,'avent',{})
                expected=data.replace(bytes.fromhex('a0e95788'),COMPACT) if data==a+b else data
                self.assertEqual(p.read_bytes(),expected)
                fit_metadata(p,'avent',{})
                self.assertEqual(p.read_bytes(),expected)

    def test_front_aim_preserves_basis(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'lamps.zmt'
            def record(x):
                return np.array([x,2.,.3,x,0,1,0,0,0,0,1,0],'<f4').tobytes()+FRONT+bytes.fromhex('800c8b6a')+bytes(4)
            path.write_bytes(record(-.7)+record(.7))
            fit_metadata(path,'gtr97',{})
            data=path.read_bytes()
            for i in [16,80]:
                basis=np.frombuffer(data,'<f4',8,i).reshape(2,4)[:,:3]
                np.testing.assert_allclose(basis@basis.T,np.eye(2),atol=1e-6)
                self.assertLess(basis[0,2],0)
            fit_metadata(path,'gtr97',{})
            self.assertEqual(data,path.read_bytes())

    def test_lfa_return_and_center(self):
        from optical_profile import fit_optics
        a={'taillight_l':np.zeros((42,3)), 'brakelight_l':np.zeros((24,3)),
           'brakelight_m':np.zeros((16,3))}
        fit_optics('lex_lfa',a)
        np.testing.assert_allclose(a['taillight_l'][:,1],-.015)
        np.testing.assert_allclose(a['brakelight_l'][:,1],-.016)
        self.assertFalse(a['brakelight_m'].any())
