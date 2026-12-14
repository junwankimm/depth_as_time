import copy,importlib,tempfile,unittest
from pathlib import Path
from depth_as_time import component_share as cs

class MetadataTests(unittest.TestCase):
 def test_assignments_identify_complementary_sharing_not_anchor(self):
  m=importlib.import_module('depth_as_time.native_attention_owt');meta=m.phase_settings('FMLM-B-OWT')
  meta.update(architecture='native_attention_mlp_anchor_owt_v1',teacher='FMLM-B-OWT',variant='mlp_anchor4',depth=12,attention_assignment=list(range(12)),mlp_assignment=[3]*4+[4]+[3]*7)
  m.validate_phase_metadata(meta)
  for key,value in [('attention_assignment',[3]*12),('mlp_assignment',[3]*4+[4]*8),('variant','anchor4')]:
   with self.assertRaises(ValueError):m.validate_phase_metadata(dict(meta,**{key:value}))
  with self.assertRaises(ValueError):cs.parse_variants('mlp_anchor4')

@unittest.skipIf(cs.torch is None,'Torch runs in Slurm')
class TensorTests(unittest.TestCase):
 def teacher(self):
  from depth_as_time.tests.test_component_share import TensorTests as Base
  teacher=Base().make_teacher();teacher.blocks.extend([copy.deepcopy(teacher.blocks[0]) for _ in range(4)]);return teacher
 def test_native_attention_is_distinct_trainable_and_exact(self):
  m=importlib.import_module('depth_as_time.native_attention_owt');t=cs.torch;teacher=self.teacher();before=copy.deepcopy(teacher.state_dict());model=m.NativeAttentionShared(teacher,4,3,2)
  g=m.initialization_gate(model,teacher);self.assertEqual(g['unique_attention_sets'],12)
  for i,b in enumerate(model.backbone.blocks):
   self.assertIs(b.mlp,model.backbone.blocks[4 if i==4 else 3].mlp)
   for part in ['attn_qkv','attn_out']:
    self.assertIsNot(getattr(b,part),getattr(teacher.blocks[i],part))
    for k,p in getattr(b,part).named_parameters():self.assertTrue(p.requires_grad);self.assertTrue(t.equal(p,getattr(teacher.blocks[i],part).state_dict()[k]))
  from depth_as_time.refine_component_ema import assert_exact
  assert_exact(teacher.state_dict(),before)
 def test_checkpoint_restores_untied_attention_and_one_mlp_exception(self):
  m=importlib.import_module('depth_as_time.native_attention_owt');t=cs.torch;teacher=self.teacher();a=m.NativeAttentionShared(teacher,4,3,2);b=m.NativeAttentionShared(teacher,4,3,2)
  from depth_as_time.refine_component_ema import assert_exact
  oa=t.optim.Adam([p for p in a.parameters() if p.requires_grad],lr=1e-4);ob=t.optim.Adam([p for p in b.parameters() if p.requires_grad],lr=1e-4);ga=t.Generator().manual_seed(1);gb=t.Generator().manual_seed(1)
  def step(model,opt,g):
   opt.zero_grad();loss=sum((p*t.randn(p.shape,generator=g)).sum() for p in model.parameters() if p.requires_grad);loss.backward();opt.step()
  for _ in range(5):step(a,oa,ga)
  for _ in range(2):step(b,ob,gb)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'last.pt';meta={'architecture':'native_attention_mlp_anchor_owt_v1'};cs.save_checkpoint(path,b,ob,gb,2,[],meta)
   c=m.NativeAttentionShared(teacher,4,3,2);oc=t.optim.Adam([p for p in c.parameters() if p.requires_grad],lr=1e-4);gc=t.Generator();cs.load_checkpoint(path,c,oc,gc,meta)
   for _ in range(3):step(c,oc,gc)
   assert_exact(a.state_dict(),c.state_dict());assert_exact(oa.state_dict(),oc.state_dict());assert_exact(ga.get_state(),gc.get_state());self.assertIsNot(c.backbone.blocks[4].mlp,c.backbone.blocks[7].mlp)
 def test_existing_attention_only_keeps_all_native_mlps(self):
  m=importlib.import_module('depth_as_time.native_attention_owt');teacher=self.teacher()
  model=cs.ComponentShared(teacher,'attention_only',donor=3,fold_batch_size=2)
  gate=m.attention_only_gate(model,teacher)
  self.assertEqual(gate['unique_native_mlps'],12);self.assertEqual(gate['unique_donor3_attention_sets'],1)

if __name__=='__main__':unittest.main()
