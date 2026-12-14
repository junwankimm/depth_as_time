import unittest
from depth_as_time.probe_diagonal_rollout import convergence_gate

class ConvergenceGateTests(unittest.TestCase):
    def test_requires_endpoint_and_ruler_stability(self):
        ruler={'same_time_drift_to_adjacent_separation_ratio':.2,'nonzero_query_matching_fraction':1.}
        self.assertTrue(convergence_gate(.96,.02,ruler)['pass'])
        self.assertFalse(convergence_gate(.94,.02,ruler)['pass'])
        self.assertFalse(convergence_gate(.96,.03,ruler)['pass'])
        self.assertFalse(convergence_gate(.96,.02,{**ruler,'same_time_drift_to_adjacent_separation_ratio':.26})['pass'])
        self.assertFalse(convergence_gate(.96,.02,{**ruler,'nonzero_query_matching_fraction':6/7})['pass'])

if __name__=='__main__':unittest.main()
