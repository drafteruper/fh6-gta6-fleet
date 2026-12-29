from unittest import TestCase
from unittest.mock import patch
import fleet_fit

class CabinHeight(TestCase):
    def height(self,h,hub=507,donor='carbonizzare',manual=0):
        cfg={'donor':donor,'offset_mm':{'seat_dside_f':[0,0,manual]}}
        anchors={'seat_dside_f':[-340,0,0],'steeringwheel':[-340,340,hub]}
        with patch.object(fleet_fit,'surface',return_value=[1]),patch.object(fleet_fit,'clearance',return_value=h):
            fleet_fit.seating(None,{'source_anchors':anchors},cfg)
        return cfg['offset_mm']['seat_dside_f'][2]
    def test_clearance(self):
        self.assertEqual(self.height(951),60)
        self.assertEqual(self.height(932),52)
        self.assertEqual(self.height(867),0)
    def test_scope(self):
        self.assertEqual(self.height(951,hub=440),0)
        self.assertEqual(self.height(951,donor='other'),0)
        self.assertEqual(self.height(951,manual=-30),-30)
