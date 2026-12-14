import unittest
import numpy as np
from depth_as_time.toy.probe_gaussian_maps import response_statistics, adjacent_changes

class GaussianMapTests(unittest.TestCase):
    def test_slope_removes_intercept_and_detects_shrinkage(self):
        x=np.random.default_rng(1).normal(size=(20,2,3))
        result=response_statistics(x,.15*x+3,.25)
        self.assertAlmostEqual(result['slope_ratio'],.6)
        self.assertAlmostEqual(result['error_per_unit_input_variance'],.01)
        self.assertAlmostEqual(result['nonlinear_residual_per_unit_input_variance'],0.)
    def test_condition_collapse_is_exactly_detected(self):
        x=np.ones(3);rows=adjacent_changes([x,x,x*2])
        self.assertEqual(rows[0]['fraction_exactly_equal'],1.)
        self.assertEqual(rows[1]['fraction_exactly_equal'],0.)
        self.assertEqual(rows[1]['relative_l2'],1.)

if __name__=='__main__':unittest.main()
