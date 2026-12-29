import unittest
from lid_fit import fit_bonnet_options


class HoodOptions(unittest.TestCase):
    def test_local_frame(self):
        matrix = [1,0,0,0,0,1,0,0,0,0,1,0,1,2,3,1]
        hood = dict(bone='bonnet_mesh', matrix=matrix, look='paint')
        slot = 'parts/sedan_bonnet_01_hi.zft'
        plan = dict(models=[dict(edits=[dict(add=[hood, dict(bone='door')])])],
                    empty=[slot, slot, 'sedan_boot_01_hi.zft'])
        fit_bonnet_options(plan, 'sedan', [500, 1000, 250])
        self.assertEqual(matrix[12:], [1,2,3,1])
        self.assertEqual(plan['empty'], ['sedan_boot_01_hi.zft'])
        main, option = plan['models']
        self.assertEqual(option['entries'], [slot, 'parts/sedan_bonnet_01_mid.zft',
                                            'parts/sedan_bonnet_01.zft'])
        part, = option['edits'][0]['add']
        self.assertEqual(part['matrix'][12:], [.5,1.75,4,1])
        self.assertEqual(part['bone'], 'sedan_bonnet_01')
        self.assertEqual(part['look'], 'paint')

    def test_missing_hood(self):
        with self.assertRaises(ValueError):
            fit_bonnet_options(dict(models=[dict(edits=[])]), 'sedan', [0,0,0])
