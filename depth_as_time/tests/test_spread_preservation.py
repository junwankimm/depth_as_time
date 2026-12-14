import importlib
import unittest
import numpy as np
from depth_as_time import owt_preservation as P

class SpreadPreservationTests(unittest.TestCase):
 def test_existing_candidates_unchanged_and_explicit_spread_contrast(self):
  m=importlib.import_module('depth_as_time.spread_preservation')
  rng=np.random.default_rng(17);f={k:rng.normal(size=(9,4)) for k in P.SETS}
  f['spread_a']=f['phase_a'].copy()
  old=P.mmd_scores(f);got=m.mmd_scores(f)
  self.assertEqual(set(got['scores']),{'original_a','native_a','phase_a','spread_a'})
  for key in P.CANDIDATES:self.assertEqual(old['scores'][key],got['scores'][key])
  self.assertEqual(got['phase_minus_spread']['mmd2_difference'],0.)
  self.assertEqual(got['phase_minus_spread']['reference_conditional_paired_jackknife_se'],0.)
 def test_conditional_contrast_matches_delete_pair_jackknife(self):
  m=importlib.import_module('depth_as_time.spread_preservation')
  rng=np.random.default_rng(19);f={k:rng.normal(size=(7,3)) for k in (*P.SETS,'spread_a')};d=m.mmd_scores(f)
  sigma=d['sigma2'];kernel=lambda a,b:np.exp(-P.squared_distances(a,b)/(2*sigma));b=f['original_b'];bb=kernel(b,b);deleted=[]
  for i in range(7):
   a=np.delete(f['phase_a'],i,0);c=np.delete(f['spread_a'],i,0)
   deleted.append(P.independent_mmd(kernel(a,a),bb,kernel(a,b))-P.independent_mmd(kernel(c,c),bb,kernel(c,b)))
  expected=np.sqrt(6/7*np.sum((deleted-np.mean(deleted))**2))
  self.assertAlmostEqual(d['phase_minus_spread']['reference_conditional_paired_jackknife_se'],expected,places=12)

if __name__=='__main__':unittest.main()
