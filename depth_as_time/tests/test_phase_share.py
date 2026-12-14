import copy,importlib,tempfile,unittest
from pathlib import Path
from depth_as_time import component_share as cs

class MetadataTests(unittest.TestCase):
 def test_phase_metadata_is_explicit_and_anchor_loader_rejects_it(self):
  m=importlib.import_module('depth_as_time.phase_share')
  meta=m.phase_settings('FMLM-B-LM1B');self.assertEqual(meta['cut'],6);self.assertEqual(meta['donor'],5)
  meta.update(architecture='two_phase_mlp_v1',teacher='FMLM-B-LM1B',variant='phase6',depth=12,mlp_assignment=[5]*6+[6]*6)
  m.validate_phase_metadata(meta)
  for key,value in [('variant','anchor6'),('cut',7),('mlp_assignment',[5]*12)]:
   with self.assertRaises(ValueError):m.validate_phase_metadata(dict(meta,**{key:value}))
  with self.assertRaises(ValueError):cs.parse_variants('phase6')
  with self.assertRaises(ValueError):m.phase_settings('unknown')

@unittest.skipIf(cs.torch is None,'Torch runs in Slurm')
class TensorTests(unittest.TestCase):
 def fixture(self):
  from depth_as_time.tests.test_component_share import TensorTests as Base
  teacher=Base().make_teacher();teacher.blocks.extend([copy.deepcopy(teacher.blocks[0]) for _ in range(4)])
  return teacher
 def test_exact_phase_sources_unique_ties_counts_and_recipient_state(self):
  m=importlib.import_module('depth_as_time.phase_share');t=cs.torch
  for cut,donor in ((6,5),(4,3)):
   teacher=self.fixture();before=copy.deepcopy(teacher.state_dict())
   anchor=cs.ComponentShared(teacher,f'anchor{cut}',donor=donor,fold_batch_size=2)
   model=m.PhaseShared(teacher,cut,donor,2);blocks=model.backbone.blocks
   self.assertEqual(cs.parameter_counts(model),cs.parameter_counts(anchor))
   self.assertEqual(len({id(b.mlp) for b in blocks}),2)
   self.assertEqual(len({id(b.attn_qkv) for b in blocks}),1)
   self.assertEqual(len({id(b.attn_out) for b in blocks}),1)
   for i,b in enumerate(blocks):
    self.assertIs(b.mlp,blocks[0 if i<cut else cut].mlp)
    for k,v in b.mlp.state_dict().items():self.assertTrue(t.equal(v,teacher.blocks[donor if i<cut else cut].mlp.state_dict()[k]))
    for component in ('norm1','norm2','adaLN_modulation'):
     for k,v in getattr(b,component).state_dict().items():self.assertTrue(t.equal(v,getattr(anchor.backbone.blocks[i],component).state_dict()[k]))
    if i:self.assertIsNot(b.norm2,blocks[0].norm2)
   for k,v in teacher.state_dict().items():self.assertTrue(t.equal(v,before[k]))
   m.initialization_gate(model,teacher)
 def test_phase_checkpoint_exactly_resumes_adam_and_noise(self):
  m=importlib.import_module('depth_as_time.phase_share');t=cs.torch
  from depth_as_time.refine_component_ema import assert_exact
  teacher=self.fixture();a=m.PhaseShared(teacher,6,5,2);b=m.PhaseShared(teacher,6,5,2)
  oa=t.optim.Adam([p for p in a.parameters() if p.requires_grad],lr=1e-4);ob=t.optim.Adam([p for p in b.parameters() if p.requires_grad],lr=1e-4)
  ga=t.Generator().manual_seed(0);gb=t.Generator().manual_seed(0)
  def step(model,opt,g):
   opt.zero_grad();loss=sum((p*t.randn(p.shape,generator=g)).sum() for p in model.parameters() if p.requires_grad);loss.backward();opt.step()
  for _ in range(5):step(a,oa,ga)
  for _ in range(2):step(b,ob,gb)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'last.pt';meta={'architecture':'two_phase_mlp_v1','variant':'phase6'};cs.save_checkpoint(p,b,ob,gb,2,[],meta)
   c=m.PhaseShared(teacher,6,5,2);oc=t.optim.Adam([p for p in c.parameters() if p.requires_grad],lr=1e-4);gc=t.Generator()
   cs.load_checkpoint(p,c,oc,gc,meta)
   for _ in range(3):step(c,oc,gc)
   assert_exact(a.state_dict(),c.state_dict());assert_exact(oa.state_dict(),oc.state_dict());assert_exact(ga.get_state(),gc.get_state())
   self.assertIs(c.backbone.blocks[6].mlp,c.backbone.blocks[11].mlp)

if __name__=='__main__':unittest.main()
