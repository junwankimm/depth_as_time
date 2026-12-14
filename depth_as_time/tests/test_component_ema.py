"""EMA must not change the raw trajectory, including across checkpoint resume."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
try:
 import torch
except ModuleNotFoundError:
 torch=None
from depth_as_time import refine_component_ema as R

class MetadataTests(unittest.TestCase):
 def test_configuration_is_fixed_and_finite(self):
  for decay in (-1,1,float('nan')):
   with self.assertRaises(ValueError):R.validate_config(decay,5)
  with self.assertRaises(ValueError):R.validate_config(.999,0)
  R.validate_config(.999,5000)
 def test_evaluation_exports_cannot_be_training_sources(self):
  for p in ({'metadata':{'evaluation_only':True}}, {'artifact_type':'evaluation_only','metadata':{}}):
   with self.assertRaisesRegex(ValueError,'evaluation'):R.require_training_payload(p)
 def test_resume_spec_cannot_change(self):
  R.validate_spec({'decay':.999},{'decay':.999})
  with self.assertRaises(ValueError):R.validate_spec({'decay':.999},{'decay':.99})

@unittest.skipIf(torch is None,'Torch is validated inside Slurm container')
class TorchTests(unittest.TestCase):
 def model(self):
  class Tied(torch.nn.Module):
   def __init__(self):
    super().__init__();self.a=torch.nn.Linear(3,2,bias=False);self.b=self.a
    with torch.no_grad():self.a.weight.copy_(torch.arange(6,dtype=torch.float32).reshape(2,3)/10)
   def forward(self,x):return self.a(x)+self.b(x)
  return Tied()
 def fixture(self):
  m=self.model();o=torch.optim.Adam(m.parameters(),lr=.01);g=torch.Generator().manual_seed(71)
  return m,o,g,R.EMA(m,.999)
 def updates(self,m,o,g,e,n):
  for _ in range(n):
   x=torch.randn(4,3,generator=g);o.zero_grad(set_to_none=True);loss=m(x).square().mean();loss.backward();o.step()
   if e is not None:e.update()
 def test_tied_weights_are_averaged_once_in_float32(self):
  m=self.model();e=R.EMA(m,.999);self.assertEqual(len(e.shadow),1)
  old=next(iter(e.shadow.values())).clone()
  with torch.no_grad():m.a.weight.add_(2)
  e.update();self.assertEqual(e.updates,1)
  expected=old*.999+m.a.weight.detach()*.001
  torch.testing.assert_close(next(iter(e.shadow.values())),expected,rtol=1e-6,atol=1e-7)
  self.assertEqual(next(iter(e.shadow.values())).dtype,torch.float32)
  self.assertIs(m.a.weight,m.b.weight)
 def test_raw_trajectory_and_noise_unchanged_by_ema(self):
  a,oa,ga,ea=self.fixture();b,ob,gb,_=self.fixture()
  self.updates(a,oa,ga,ea,7);self.updates(b,ob,gb,None,7)
  R.assert_exact(R.trainable_state(a),R.trainable_state(b));R.assert_exact(oa.state_dict(),ob.state_dict())
  self.assertTrue(torch.equal(ga.get_state(),gb.get_state()))
 def test_uninterrupted_matches_atomic_resume_exactly(self):
  a,oa,ga,ea=self.fixture();b,ob,gb,eb=self.fixture()
  self.updates(a,oa,ga,ea,7);self.updates(b,ob,gb,eb,3)
  payload=R.checkpoint_payload(b,ob,gb,3,[],{},eb,{'source_step':0})
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'state.pt';R.atomic_save(payload,path);saved=torch.load(path,weights_only=False)
  c,oc,gc,ec=self.fixture();R.restore_raw(saved,c,oc,gc,{})
  ec.load_state_dict(saved['ema']);self.updates(c,oc,gc,ec,4)
  R.assert_exact(R.trainable_state(a),R.trainable_state(c));R.assert_exact(oa.state_dict(),oc.state_dict())
  R.assert_exact(ea.state_dict(),ec.state_dict());self.assertTrue(torch.equal(ga.get_state(),gc.get_state()))
 def test_export_is_compatible_for_eval_but_cannot_resume(self):
  from depth_as_time.component_share import load_checkpoint
  from depth_as_time.eval_component_share import checked_metadata
  m,o,g,e=self.fixture();metadata={'hidden_weight':1.}
  export=R.export_payload(m,e,5,metadata,{'source_step':0},'ema')
  self.assertNotIn('optimizer',export);self.assertNotIn('generator',export)
  checked_metadata(export['metadata'],export['metadata'])
  before=R.trainable_state(m)
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'evaluation.pt';R.atomic_save(export,path)
   with self.assertRaises(ValueError):load_checkpoint(path,m,o,g,metadata)
  R.assert_exact(before,R.trainable_state(m))
  with self.assertRaises(ValueError):R.restore_raw(export,m,o,g,metadata)
 def test_resume_rejects_invalid_ema_shape_and_decay(self):
  m,_,_,e=self.fixture();state=e.state_dict();state['decay']=.99
  with self.assertRaises(ValueError):e.load_state_dict(state)
  state=e.state_dict();name=next(iter(state['shadow']));state['shadow'][name]=torch.zeros(1)
  with self.assertRaises(ValueError):e.load_state_dict(state)
 def test_atomic_failure_preserves_existing_checkpoint(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'state.pt';R.atomic_save({'step':3},p)
   with patch.object(R.torch,'save',side_effect=RuntimeError('write failure')):
    with self.assertRaises(RuntimeError):R.atomic_save({'step':4},p)
   self.assertEqual(torch.load(p,weights_only=False)['step'],3)

if __name__=='__main__':unittest.main()
