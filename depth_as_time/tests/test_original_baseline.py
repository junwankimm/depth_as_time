import unittest
import numpy as np
from depth_as_time.probe_original_baseline import validate_source, exact_reproduction

class OriginalBaselineTests(unittest.TestCase):
    def test_actual_generation_seed_and_model_not_directory_label(self):
        record = {'args': {'seed': 20261123}, 'models': {'original': {'generation': {
            'vocabulary_noise': {'seed': 20261223, 'n': 4}}}}}
        result = validate_source(record, np.zeros((4, 128), dtype=np.int64), expected_n=4)
        self.assertEqual(result['generation_seed'], 20261223)
        self.assertEqual(result['driver_seed'], 20261123)
        self.assertEqual(result['model'], 'original FMLM-B-LM1B, vocabulary-space Gaussian noise')
        with self.assertRaises(ValueError):
            validate_source(record, np.zeros((4, 127), dtype=np.int64), expected_n=4)
    def test_reproduction_rejects_finite_tiny_drift_or_length_change(self):
        x=np.ones((16, 3),np.float32); lengths=np.full(16,128)
        self.assertEqual(exact_reproduction(x,x.copy(),lengths,lengths)['max_abs_error'],0)
        changed=x.copy(); changed[0,0]=np.nextafter(changed[0,0],np.float32(2))
        with self.assertRaises(ValueError): exact_reproduction(x,changed,lengths,lengths)
        with self.assertRaises(ValueError): exact_reproduction(x,x,lengths,lengths-1)
    def test_reproduction_rejects_nan_even_equal_positions(self):
        x=np.full((16,3),np.nan,np.float32)
        with self.assertRaises(ValueError): exact_reproduction(x,x,np.ones(16),np.ones(16))

if __name__=='__main__': unittest.main()
