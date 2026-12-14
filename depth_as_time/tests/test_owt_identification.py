import unittest
import numpy as np


class OWTIdentificationTests(unittest.TestCase):
    def test_factorial_orientation_separates_slot_source_interaction(self):
        from depth_as_time.summarize_owt_identification import factorial_contrasts
        cells={(4,4):np.ones(3)*.8,(4,5):np.ones(3)*.4,
               (5,4):np.ones(3)*.3,(5,5):np.ones(3)*.6}
        r=factorial_contrasts(cells)
        np.testing.assert_allclose(r['interaction'],.7)
        np.testing.assert_allclose(r['slot4_minus_slot5_averaged_over_sources'],.15)
        np.testing.assert_allclose(r['source4_minus_source5_averaged_over_slots'],.05)

    def test_pairing_rejects_equal_shape_different_teacher_tokens(self):
        from depth_as_time.summarize_owt_identification import check_tokens
        x=np.arange(12).reshape(3,4)
        check_tokens(x,x.copy())
        with self.assertRaises(ValueError):check_tokens(x,x[:,::-1])


if __name__=='__main__':unittest.main()
