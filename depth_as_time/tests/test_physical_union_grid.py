import unittest
import numpy as np
from depth_as_time.probe_diagonal_rollout import physical_union_grid

class PhysicalUnionGridTests(unittest.TestCase):
    def test_exact_queries_and_actual_dt_survive_saturating_inverse(self):
        canonical=np.array([0,.101,.203,.305,.407,.509,.611,.713],np.float32)
        grids=[physical_union_grid(n,canonical,lambda t:np.where(t>.8,1.,np.interp(t,canonical,np.arange(8)/8))) for n in (16,32)]
        for n,g in zip((16,32),grids):
            self.assertEqual(g['actual_steps'],n+7)
            np.testing.assert_array_equal(g['physical_t'][g['query_indices']],canonical)
            np.testing.assert_array_equal(g['tau'][g['query_indices']],np.arange(8,dtype=np.float32)/8)
            self.assertEqual(g['tau'][0],0.);self.assertEqual(g['physical_t'][-2],(n-1)/n)
            self.assertEqual(g['tau'][-2],1.)
            self.assertTrue(np.all(np.diff(g['physical_t'])>0))
        np.testing.assert_array_equal(grids[0]['physical_t'][grids[0]['query_indices']],grids[1]['physical_t'][grids[1]['query_indices']])
    def test_rejects_wrong_query_count(self):
        with self.assertRaises(ValueError):physical_union_grid(16,np.array([0,.2]),lambda t:t)

if __name__=='__main__':unittest.main()
