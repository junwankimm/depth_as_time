import unittest
import numpy as np
from depth_as_time import owt_neighbor_preservation as A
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
  self.assertAlmostEqual(d['native4_minus_native5']['reference_conditional_paired_jackknife_se'],expected,places=12)
  f[A.CELLS[1]]=f[A.CELLS[0]].copy();d=A.metrics(f)
  self.assertEqual(d['native4_minus_native5']['mmd2_difference'],0.)
  self.assertEqual(d['native4_minus_native5']['reference_conditional_paired_jackknife_se'],0.)

if __name__=='__main__':unittest.main()

class PrimaryProtocolTests(unittest.TestCase):
 def test_rejects_changed_primary_seed_assignment_and_feature_protocol(self):
  import copy
  m={'teacher':'FMLM-B-OWT','architecture':'native_attention_mlp_anchor_owt_v1','variant':'mlp_anchor4','cut':4,'donor':3,'seed':1,'fold_batch_size':2,'attention_assignment':list(range(12)),'mlp_assignment':[3]*4+[4]+[3]*7}
  source={'metadata':m,'parameters':{'whole_model':115374418,'blocks':37830144,'trainable':37830144}}
  p={'status':'complete','generation_seed':20261229,'training_seed':1,'step':10000,'n':1024,'batch_size':2,'actual_original_a_tokens_exact':True,'original_a_first16_features_exact':True,'protocol':P.PROTOCOL,'sets':{'native_attention_a':{'source':source,'feature_metadata':{'protocol':P.PROTOCOL,'seed':20261229}}}}
  A.validate_primary(p)
  for key,value in [('generation_seed',20261117),('batch_size',8),('actual_original_a_tokens_exact',False)]:
   q=copy.deepcopy(p);q[key]=value
   with self.assertRaises(ValueError):A.validate_primary(q)
  q=copy.deepcopy(p);q['sets']['native_attention_a']['source']['metadata']['mlp_assignment'][4]=3
  with self.assertRaises(ValueError):A.validate_primary(q)
  q=copy.deepcopy(p);q['sets']['native_attention_a']['feature_metadata']['seed']=0
  with self.assertRaises(ValueError):A.validate_primary(q)
