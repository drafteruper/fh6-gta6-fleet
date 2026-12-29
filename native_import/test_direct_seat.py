"""Long seat corrections should leave the animated base alone."""
from unittest import TestCase
from unittest.mock import patch
from fit import Rig

class DirectSeat(TestCase):
    def setUp(self):
        self.rig=Rig.__new__(Rig)
        self.rig.names=['chassis','seat_base_lf_mover','seat_dside_f','seat_pside_f']
        self.rig.parents=[-1,0,1,0]

    def test_correct_child(self):
        with patch.object(self.rig,'_move') as move:
            self.rig.move('seat_dside_f',[81,540,-104],'direct_forward')
            self.assertEqual(move.call_args.args[0],'seat_dside_f')
            self.assertEqual(move.call_args.args[2],'anchor')

    def test_bounded_scope(self):
        with patch.object(self.rig,'_move') as move:
            for joint,offset in [('seat_dside_f',[0,551,0]),('seat_pside_f',[0,540,0]),
                                 ('chassis',[0,540,0]),('seat_dside_f',[0,-510,0]),
                                 ('seat_dside_f',[451,540,0]),('seat_dside_f',[0,540,float('nan')])]:
                with self.subTest(joint=joint,offset=offset), self.assertRaises(ValueError):
                    self.rig.move(joint,offset,'direct_forward')
            move.assert_not_called()
