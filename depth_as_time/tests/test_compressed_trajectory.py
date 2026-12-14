import unittest
import numpy as np
from depth_as_time import probe_compressed_trajectory as P
try:
 import torch
except ModuleNotFoundError:torch=None

class TrajectoryTests(unittest.TestCase):
 def test_final_failure_is_never_even_after_early_match(self):
  pred=np.array([[[5,7],[5,8],[4,8]]]);target=np.array([[5,8]])
  match,permanent,commit=P.fixed_target_profile(pred,target)
  np.testing.assert_array_equal(commit,[[3,1]])
  np.testing.assert_array_equal(permanent[0,:,0],[False,False,False])
  np.testing.assert_array_equal(match[0,:,0],[True,True,False])
 def test_permanent_match_requires_no_later_reversal(self):
  pred=np.array([[[2],[3],[2],[2]]]);target=np.array([[2]])
  _,permanent,commit=P.fixed_target_profile(pred,target)
  self.assertEqual(commit.item(),2)
  np.testing.assert_array_equal(permanent.ravel(),[False,False,True,True])
 def test_all_tokens_remain_in_group_denominator(self):
  pred=np.array([[[1,0],[1,0]],[[0,9],[0,9]]]);target=np.ones((2,2),dtype=int)
  mask=np.array([[True,True],[True,False]])
  row=P.summarize_group(pred,target,mask,n_boot=50)
  self.assertEqual(row['n_tokens'],3)
  np.testing.assert_allclose(row['match_probability'],[1/3,1/3])
  self.assertAlmostEqual(row['never_fraction'],2/3)
  self.assertEqual(sum(row['fixed_target_commit_counts']),3)
 def test_reference_gate_rejects_any_token_mismatch(self):
  P.check_tokens(np.array([[1,2]]),np.array([[1,2]]),'fixture')
  with self.assertRaises(ValueError):P.check_tokens(np.array([[1,3]]),np.array([[1,2]]),'fixture')
 def test_empty_group_is_explicit(self):
  p=np.zeros((2,3,4),dtype=int);y=np.zeros((2,4),dtype=int)
  self.assertEqual(P.summarize_group(p,y,np.zeros_like(y,dtype=bool))['n_tokens'],0)

@unittest.skipIf(torch is None,'Torch validated inside Slurm')
class GeometryTests(unittest.TestCase):
 def test_relative_error_decomposes_into_norm_and_direction(self):
  t=torch.tensor([[[1.,2.],[3.,4.]]]);h=t*2
  mse,cosine,ratio=P.hidden_geometry(h,t)
  torch.testing.assert_close(mse,torch.ones(1));torch.testing.assert_close(cosine,torch.ones(1));torch.testing.assert_close(ratio,torch.full((1,),2.))
  torch.testing.assert_close(mse,ratio.square()+1-2*ratio*cosine)
 def test_readonly_hook_removes_itself_after_exception(self):
  layer=torch.nn.Linear(2,2)
  def fail():
   layer(torch.ones(1,2));raise RuntimeError('fixture')
  with self.assertRaises(RuntimeError):P.capture_logits(fail,layer)
  self.assertEqual(len(layer._forward_hooks),0)

@unittest.skipIf(torch is None,'Torch validated inside Slurm')
class NormalizationTests(unittest.TestCase):
 def test_common_mean_shift_is_removed_by_actual_norm(self):
  t=torch.tensor([[[1.,2.,4.],[5.,6.,8.]]]);h=t+torch.tensor([[[100.],[-30.]]])
  norm=torch.nn.LayerNorm(3,elementwise_affine=False)
  d=P.normalization_geometry(h,t,norm,norm)
  mse=P.hidden_geometry(h,t)[0]
  torch.testing.assert_close(d['mean_error_term'],mse)
  torch.testing.assert_close(d['centered_error_term'],torch.zeros(1),atol=1e-8,rtol=0)
  self.assertLess(float(d['post_norm_relative_mse']),1e-10)
 def test_uses_actual_norm_weights_not_an_unweighted_surrogate(self):
  t=torch.tensor([[[1.,2.,4.],[5.,6.,8.]]]);left=torch.nn.LayerNorm(3);right=torch.nn.LayerNorm(3)
  with torch.no_grad():left.weight.fill_(2)
  d=P.normalization_geometry(t,t,left,right)
  torch.testing.assert_close(d['post_norm_relative_mse'],torch.ones(1))
  torch.testing.assert_close(d['mean_error_term']+d['centered_error_term'],torch.zeros(1))
 def test_mean_centered_energy_identity_and_fraction_bounds(self):
  g=torch.Generator().manual_seed(42);t=torch.randn(2,5,7,generator=g);h=torch.randn(2,5,7,generator=g)
  norm=torch.nn.LayerNorm(7);d=P.normalization_geometry(h,t,norm,norm)
  torch.testing.assert_close(d['mean_error_term']+d['centered_error_term'],P.hidden_geometry(h,t)[0],rtol=2e-6,atol=1e-6)
  for key in ('teacher_mean_fraction','student_mean_fraction'):
   self.assertTrue(bool(((d[key]>=0)&(d[key]<=1)).all()))

if __name__=='__main__':unittest.main()
