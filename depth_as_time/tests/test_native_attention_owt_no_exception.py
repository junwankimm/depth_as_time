import copy,importlib,tempfile,unittest
from pathlib import Path
from depth_as_time import component_share as cs

class MetadataTests(unittest.TestCase):
 def test_no_exception_metadata_cannot_be_confused_with_old_all_or_anchor(self):
  m=importlib.import_module('depth_as_time.native_attention_owt_no_exception')
  meta=m.architecture_metadata();m.validate_metadata(meta)
  for key,value in [('variant','all'),('variant','mlp_anchor4'),('attention_assignment',[3]*12),('mlp_assignment',[3]*4+[4]+[3]*7),('donor',5),('teacher','FMLM-B-LM1B'),('architecture','native_attention_one_mlp_v1')]:
   with self.assertRaises(ValueError):m.validate_metadata(dict(meta,**{key:value}))

@unittest.skipIf(cs.torch is None,'Torch tests run inside Slurm')
class TensorTests(unittest.TestCase):
 def teacher(self):
  from depth_as_time.tests.test_component_share import TensorTests as Base
  t=Base().make_teacher();t.blocks.extend([copy.deepcopy(t.blocks[0]) for _ in range(4)]);return t
 def test_exact_sources_aliases_and_one_mlp_parameter_difference(self):
  m=importlib.import_module('depth_as_time.native_attention_owt_no_exception');teacher=self.teacher();before=copy.deepcopy(teacher.state_dict());model=m.NoExceptionOWT(teacher,fold_batch_size=2)
  gate=m.initialization_gate(model,teacher)
  self.assertEqual(gate['unique_attention_sets'],12);self.assertEqual(gate['unique_mlps'],1)
  from depth_as_time.refine_component_ema import assert_exact
  assert_exact(teacher.state_dict(),before)
  for b in model.backbone.blocks:self.assertIs(b.mlp,model.backbone.blocks[3].mlp)
 def test_serialized_resume_preserves_one_mlp_and_adam_rng(self):
  m=importlib.import_module('depth_as_time.native_attention_owt_no_exception');t=cs.torch;teacher=self.teacher()
  a=m.NoExceptionOWT(teacher,fold_batch_size=2);b=m.NoExceptionOWT(teacher,fold_batch_size=2)
  oa=t.optim.Adam([p for p in a.parameters() if p.requires_grad],lr=1e-4);ob=t.optim.Adam([p for p in b.parameters() if p.requires_grad],lr=1e-4);ga=t.Generator().manual_seed(1);gb=t.Generator().manual_seed(1)
  def step(model,opt,g):
   opt.zero_grad();loss=sum((p*t.randn(p.shape,generator=g)).sum() for p in model.parameters() if p.requires_grad);loss.backward();opt.step()
  for _ in range(5):step(a,oa,ga)
  for _ in range(2):step(b,ob,gb)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'last.pt';meta=m.architecture_metadata();cs.save_checkpoint(path,b,ob,gb,2,[],meta)
   c=m.NoExceptionOWT(teacher,fold_batch_size=2);oc=t.optim.Adam([p for p in c.parameters() if p.requires_grad],lr=1e-4);gc=t.Generator();cs.load_checkpoint(path,c,oc,gc,meta)
   for _ in range(3):step(c,oc,gc)
   from depth_as_time.refine_component_ema import assert_exact
   assert_exact(a.state_dict(),c.state_dict());assert_exact(oa.state_dict(),oc.state_dict());assert_exact(ga.get_state(),gc.get_state())
   self.assertEqual(len({id(x.mlp) for x in c.backbone.blocks}),1)

class EvaluationSchemaTests(unittest.TestCase):
 def test_teacher_metadata_is_present_and_wrong_OWT_shape_rejected(self):
  import numpy as np,math
  m=importlib.import_module('depth_as_time.native_attention_owt_no_exception')
  tokens=np.tile(np.arange(1024)%2,(2,1));d=m.evaluation_base(tokens)
  self.assertEqual(d['args'],{'n':2,'batch_size':2,'seed':20261117})
  self.assertEqual(d['teacher']['name'],'FMLM-B-OWT');self.assertAlmostEqual(d['teacher']['entropy'],math.log(2))
  self.assertEqual(d['tokenizer'],'openai-community/gpt2')
  with self.assertRaises(ValueError):m.evaluation_base(tokens[:,:128])
  with self.assertRaises(ValueError):m.evaluation_base(tokens[:1])

if __name__=='__main__':unittest.main()
