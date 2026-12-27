"""Synthetic wheel fitting tests. No game files required."""
import unittest
from unittest.mock import patch
import struct
import wheel_check
from road_wheels import recipes,complete

class WheelFit(unittest.TestCase):
    def test_symmetry_and_limits(self):
        for pair,offset in [((26,0),-34),((12,-20),-20),((69,69),-74),((5,6),None),((12,-60),None)]:
            with self.subTest(pair=pair):
                cfg={}
                sample={'wheel_lf':{'overhang_mm':pair[0]},'wheel_rf':{'overhang_mm':pair[1]}}
                with patch.object(wheel_check,'check',return_value=sample):
                    wheel_check.align(None,None,{},cfg)
                self.assertEqual(cfg.get('front_outward_mm'),offset)
                self.assertNotIn('rear_outward_mm',cfg)

    def test_trim_extension_at_page_boundary(self):
        b=bytearray(65520)
        struct.pack_into('<Q',b,56,0x50000060)
        struct.pack_into('<H',b,76,2)
        struct.pack_into('<IIQIIQ',b,96,74,24,0x50000080,0x51019114,432,0x500000a0)
        struct.pack_into('<6I',b,128,9,1,2,8,1,7)
        for i,(size,off) in enumerate(((3,0),(2,12),(1,20))):
            struct.pack_into('<IIQ',b,192+144*i,size,size,off<<20|1)
        b.extend(struct.pack('<8sQ8sQ',b'VCSLIKE',0,b'VCSVIRT',len(b)))
        names={1:'rim_a',2:'tyre_a'}
        choices={'rim':1,'tyre':2}
        self.assertEqual(complete(b,names,choices),2)
        self.assertEqual([list(r.values()) for r in recipes(b)],[[9,1,2],[8,1,2],[7,1,2]])
        self.assertEqual(struct.unpack_from('<Q',b,len(b)-8)[0],len(b)-32)
        snapshot=bytes(b)
        self.assertEqual(complete(b,names,choices),0)
        self.assertEqual(b,snapshot)

if __name__=='__main__':unittest.main()
