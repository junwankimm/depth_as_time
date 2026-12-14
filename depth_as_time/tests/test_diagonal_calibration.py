import unittest
import numpy as np
from depth_as_time.probe_diagonal_calibration import conditional_curves, source_control_gate

class DiagonalCalibrationTests(unittest.TestCase):
    def test_last_diagonal_query_is_eligible_not_an_answer_identity(self):
        def rows(last):return {f'query_{i}':{'validation_r2':last if i==8 else .2,'r2':last if i==8 else .2,'per_sequence_sse':[1-last if i==8 else .8]*3,'per_sequence_sst':[1.]*3} for i in range(9)}
        base=rows(.2);aug=rows(.7);null=rows(.1)
        result=conditional_curves(base,aug,null)
        self.assertEqual(result['raw_delta_selection']['index'],8)
        self.assertEqual(result['relative_gain_selection']['index'],8)
        self.assertAlmostEqual(result['relative_residual_gain_by_query'][8],.625)
    def test_residual_gain_uses_error_sums_not_average_individual_ratios(self):
        b={f'query_{i}':{'validation_r2':.2,'r2':.5,'per_sequence_sse':[1.,9.],'per_sequence_sst':[10.,10.]} for i in range(9)}
        a={f'query_{i}':{'validation_r2':.3,'r2':.59,'per_sequence_sse':[.1,8.1],'per_sequence_sst':[10.,10.]} for i in range(9)}
        r=conditional_curves(b,a,b)
        self.assertAlmostEqual(r['relative_residual_gain_by_query'][0],.18)
        self.assertAlmostEqual(r['raw_delta_r2_by_query'][0],.09)
    def test_normalized_sensitivity_preserves_baseline_and_endpoint_gate(self):
        x=np.ones((2,3,4),np.float32);raw={'answer':x,'layer_0':x*2};norm={**raw,'layer_12':x+1e-6}
        self.assertLess(source_control_gate(raw,norm)['endpoint_error'],2e-6)
        with self.assertRaises(ValueError):source_control_gate(raw,{**norm,'layer_12':x+3e-6})
        with self.assertRaises(ValueError):source_control_gate(raw,{**norm,'layer_0':x*2+1e-6})

if __name__=='__main__':unittest.main()
