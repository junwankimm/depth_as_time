import copy
import importlib
import tempfile
import unittest
from pathlib import Path
from depth_as_time import component_share as cs


class MetadataTests(unittest.TestCase):
 def test_fixed_assignment_is_distinct_and_rejects_anchor_or_phase_metadata(self):
  m=importlib.import_module('depth_as_time.spread_share')
  self.assertEqual(m.ASSIGNMENT,[3,4,4,3,4,4,3,4,4,3,4,4])
  meta=dict(architecture='spread_mlp_v1',variant='spread4',teacher='FMLM-B-OWT',depth=12,donor=3,cut=4,mlp_assignment=m.ASSIGNMENT)
  m.validate_metadata(meta)
  for key,value in [('variant','phase4'),('teacher','FMLM-B-LM1B'),('mlp_assignment',[3]*4+[4]*8)]:
   with self.assertRaises(ValueError):m.validate_metadata(dict(meta,**{key:value}))
  with self.assertRaises(ValueError):cs.parse_variants('spread4')


@unittest.skipIf(cs.torch is None,'Torch runs in Slurm')
class TensorTests(unittest.TestCase):
 def teacher(self):
  from depth_as_time.tests.test_phase_share import TensorTests as Base
  return Base().fixture()
 def test_exact_source_ties_capacity_and_unchanged_recipient_states(self):
  from depth_as_time import spread_share as m,phase_share as p
  from depth_as_time.refine_component_ema import assert_exact
  teacher=self.teacher();before=copy.deepcopy(teacher.state_dict())
  spread=m.SpreadShared(teacher,2);phase=p.PhaseShared(teacher,4,3,2)
  self.assertEqual(cs.parameter_counts(spread),cs.parameter_counts(phase))
  self.assertEqual(sum(b.mlp is spread.backbone.blocks[0].mlp for b in spread.backbone.blocks),4)
  self.assertEqual(sum(b.mlp is spread.backbone.blocks[1].mlp for b in spread.backbone.blocks),8)
  for i,b in enumerate(spread.backbone.blocks):
   assert_exact(b.mlp.state_dict(),teacher.blocks[m.ASSIGNMENT[i]].mlp.state_dict())
   for name in ('norm1','norm2','adaLN_modulation'):
    assert_exact(getattr(b,name).state_dict(),getattr(phase.backbone.blocks[i],name).state_dict())
  assert_exact(before,teacher.state_dict());m.initialization_gate(spread,teacher)
 def test_checkpoint_restores_ties_optimizer_and_generator_exactly(self):
  from depth_as_time import spread_share as m
  from depth_as_time.refine_component_ema import assert_exact
  t=cs.torch;teacher=self.teacher();a=m.SpreadShared(teacher,2);b=m.SpreadShared(teacher,2)
  oa=t.optim.Adam(a.parameters(),lr=1e-4);ob=t.optim.Adam(b.parameters(),lr=1e-4)
  ga=t.Generator().manual_seed(0);gb=t.Generator().manual_seed(0)
  def update(model,opt,gen):
   opt.zero_grad();loss=sum((p*t.randn(p.shape,generator=gen)).sum() for p in model.parameters() if p.requires_grad);loss.backward();opt.step()
  for _ in range(5):update(a,oa,ga)
  for _ in range(2):update(b,ob,gb)
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'last.pt';meta={'variant':'spread4'};cs.save_checkpoint(path,b,ob,gb,2,[],meta)
   c=m.SpreadShared(teacher,2);oc=t.optim.Adam(c.parameters(),lr=1e-4);gc=t.Generator()
   cs.load_checkpoint(path,c,oc,gc,meta)
   for _ in range(3):update(c,oc,gc)
   assert_exact(a.state_dict(),c.state_dict());assert_exact(oa.state_dict(),oc.state_dict());assert_exact(ga.get_state(),gc.get_state())
   self.assertIs(c.backbone.blocks[0].mlp,c.backbone.blocks[9].mlp)
   self.assertIs(c.backbone.blocks[1].mlp,c.backbone.blocks[11].mlp)

if __name__=='__main__':unittest.main()
