import importlib
import unittest
try:
 import torch
except ModuleNotFoundError:
 torch=None

@unittest.skipIf(torch is None,'Torch checks run in Slurm')
class NormalizedHintTests(unittest.TestCase):
 def test_teacher_identical_hidden_has_exact_zero_loss(self):
  m=importlib.import_module('depth_as_time.refine_component_normalized_hint')
  norm=torch.nn.LayerNorm(4).requires_grad_(False);h=[torch.arange(24,dtype=torch.float32).reshape(2,3,4)]
  raw,normalized=m.hidden_terms(h,h,norm,norm)
  self.assertEqual(raw.item(),0);self.assertEqual(normalized.item(),0)
 def test_frozen_norm_has_finite_nonzero_input_gradient(self):
  m=importlib.import_module('depth_as_time.refine_component_normalized_hint')
  norm=torch.nn.LayerNorm(4).requires_grad_(False)
  h=torch.tensor([[[1.,2.,3.,4.],[4.,1.,3.,2.]]],requires_grad=True);t=h.detach().flip(-1)
  _,loss=m.hidden_terms([h],[t],norm,norm);loss.backward()
  self.assertTrue(torch.isfinite(h.grad).all());self.assertGreater(h.grad.abs().sum().item(),0)
  self.assertIsNone(norm.weight.grad);self.assertIsNone(norm.bias.grad)
 def test_learned_weights_used_and_sequence_denominators_preserved(self):
  m=importlib.import_module('depth_as_time.refine_component_normalized_hint')
  norm=torch.nn.LayerNorm(4).requires_grad_(False)
  with torch.no_grad():norm.weight.copy_(torch.tensor([.1,1.,2.,4.]))
  h=torch.arange(24,dtype=torch.float32).reshape(2,3,4);t=h.roll(1,-1)
  raw,loss=m.hidden_terms([h],[t],norm,norm)
  x,y=norm(h),norm(t);expected=((x-y).square().sum((1,2))/y.square().sum((1,2))).mean()
  torch.testing.assert_close(loss,expected,rtol=0,atol=0)
  unit=torch.nn.LayerNorm(4).requires_grad_(False);_,other=m.hidden_terms([h],[t],unit,unit)
  self.assertGreater(abs(loss.item()-other.item()),.01)
 def test_raw_objective_resume_rejects_new_metric_metadata(self):
  from depth_as_time.component_share import validate_resume
  with self.assertRaisesRegex(ValueError,'hidden_metric'):
   validate_resume({'lr':1e-4,'hidden_metric':'actual_frozen_output_layernorm_relative_mse'},{'lr':1e-4})

if __name__=='__main__':unittest.main()
