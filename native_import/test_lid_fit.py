"""Regression tests for lid fitting. Uses only synthetic vehicle geometry."""
import unittest
from unittest.mock import patch
import numpy as np
from lid_fit import bind_lids

class LidFit(unittest.TestCase):
    def fit(self, anchor=None, length=1400, swapped=False, width=1200):
        # The donor mount is close to the latch of the incoming hatch.
        y=np.linspace(-2100, -2100+length, 41)
        x=np.linspace(-width/2,width/2,31)
        vertices=np.array([(u,400+(v+2100)*.2,-v) for u in x for v in y])/1000
        scene={'pieces':[{'name':'boot','origin':[0,.4,-1.2 if swapped else 1.8]},
                         {'name':'bonnet','origin':[0,.4,1.8 if swapped else -1.2]}]}
        report={'source_anchors':{'boot':anchor},'issues':[],
                'parts':[{'on':'boot','file':'virtual','finish':'paint'}]}
        with patch('lid_fit.read',return_value=({},dict(POSITION=vertices),np.arange(len(vertices)))):
            bind_lids(report,scene)
        return report

    def test_keep_cabin_hinge(self):
        self.assertEqual(self.fit([0,-725,680])['lid_targets']['boot'], [0,-725,680])

    def test_missing_or_latch_anchor(self):
        for anchor in (None,[0,-2100,400]):
            self.assertAlmostEqual(self.fit(anchor)['lid_targets']['boot'][1],-700)

    def test_narrow_trim_does_not_define_a_hinge(self):
        self.assertNotIn('boot', self.fit(width=300)['lid_targets'])

    def test_small_deck_keeps_nearest_edge(self):
        self.assertAlmostEqual(self.fit(length=300)['lid_targets']['boot'][1],-1800)

    def test_reverse_clamshell_keeps_donor_orientation(self):
        r=self.fit(swapped=True)
        self.assertTrue(r['swapped_lids'])
        self.assertEqual(r['parts'][0]['on'],'bonnet')
        self.assertAlmostEqual(r['lid_targets']['bonnet'][1],-2100)
