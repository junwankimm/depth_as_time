import unittest
from depth_as_time.probe_conditional_residual import validate_required_gate
class GateTests(unittest.TestCase):
    def test_cached_failed_gate_cannot_be_reused(self):
        b={'x':{'r2':.5}}
        with self.assertRaises(ValueError):validate_required_gate('duplicate_answer',{'projection':{'numerical_zero':False},'fits':b},b,{'duplicate_answer'})
        with self.assertRaises(ValueError):validate_required_gate('layer_12',{'projection':{'numerical_zero':True},'fits':{'x':{'r2':.6}}},b,{'layer_12'})
        validate_required_gate('layer_12',{'projection':{'numerical_zero':True},'fits':b},b,{'layer_12'})
