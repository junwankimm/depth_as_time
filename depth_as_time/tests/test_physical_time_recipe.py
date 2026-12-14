import argparse
from pathlib import Path
import unittest
import numpy as np
from depth_as_time.toy.train_matched_mse import IdentityTime, scientific_arguments

class PhysicalTimeTests(unittest.TestCase):
    def test_identity_preserves_sample_values_without_rng_or_copy(self):
        clock=IdentityTime();values=np.array([0.,.5,.8,.9,.95,.99,1.])
        self.assertIs(clock.tau_to_t(values),values)
        self.assertIs(clock.t_to_tau(values),values)
        self.assertTrue(np.all(np.diff(clock.t_to_tau(values))>0))
    def test_execution_chunk_limit_excluded_from_scientific_manifest(self):
        args=argparse.Namespace(time_coordinate='physical',seed=0,out=Path('/scratch/test'),resume=False,max_new_cells=1)
        before=scientific_arguments(args)
        args.resume=True;args.max_new_cells=4
        self.assertEqual(before,scientific_arguments(args))
        args.time_coordinate='categorical'
        self.assertNotEqual(before,scientific_arguments(args))

if __name__=='__main__':unittest.main()
