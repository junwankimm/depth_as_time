import unittest
import numpy as np
from depth_as_time import owt_allocation_preservation as A
from depth_as_time import owt_preservation as P

class AllocationPreservationTests(unittest.TestCase):
 def test_named_contrast_matches_direct_delete_pair_jackknife(self):
  rng=np.random.default_rng(19)
  f={k:rng.normal(size=(7,3)) for k in ('original_a','original_b','calibration_c',*A.CELLS)}
  d=A.metrics(f);self.assertEqual(set(d['scores']),{'original_a',*A.CELLS})
  sigma=d['sigma2'];kernel=lambda a,b:np.exp(-P.squared_distances(a,b)/(2*sigma))
  b=f['original_b'];bb=kernel(b,b);deleted=[]
  for i in range(7):
   a=np.delete(f[A.CELLS[0]],i,0);c=np.delete(f[A.CELLS[1]],i,0)
   deleted.append(P.independent_mmd(kernel(a,a),bb,kernel(a,b))-P.independent_mmd(kernel(c,c),bb,kernel(c,b)))
  expected=np.sqrt(6/7*np.sum((deleted-np.mean(deleted))**2))
  self.assertAlmostEqual(d['native_attention_minus_attention_only']['reference_conditional_paired_jackknife_se'],expected,places=12)
  f[A.CELLS[1]]=f[A.CELLS[0]].copy();d=A.metrics(f)
  self.assertEqual(d['native_attention_minus_attention_only']['mmd2_difference'],0.)
  self.assertEqual(d['native_attention_minus_attention_only']['reference_conditional_paired_jackknife_se'],0.)

if __name__=='__main__':unittest.main()
