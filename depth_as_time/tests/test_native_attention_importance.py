import copy,importlib,tempfile,unittest
from pathlib import Path
from depth_as_time import component_share as cs

class MetadataTests(unittest.TestCase):
 def test_assignments_identify_complementary_sharing_not_anchor(self):
  m=importlib.import_module('depth_as_time.native_attention_importance');meta=m.phase_settings('FMLM-B-LM1B')
  meta.update(architecture='native_attention_mlp_importance_v1',teacher='FMLM-B-LM1B',variant='mlp_anchor0',depth=12,attention_assignment=list(range(12)),mlp_assignment=[0]+[5]*11)
  m.validate_phase_metadata(meta)
  for key,value in [('attention_assignment',[5]*12),('mlp_assignment',[0]*12),('variant','anchor0'),('architecture','native_attention_mlp_neighbor_v1'),('architecture','native_attention_mlp_anchor_v1'),('cut',7)]:
   with self.assertRaises(ValueError):m.validate_phase_metadata(dict(meta,**{key:value}))
  with self.assertRaises(ValueError):cs.parse_variants('mlp_anchor0')

@unittest.skipIf(cs.torch is None,'Torch runs in Slurm')
class TensorTests(unittest.TestCase):
 def teacher(self):
  from depth_as_time.tests.test_component_share import TensorTests as Base
  teacher=Base().make_teacher();teacher.blocks.extend([copy.deepcopy(teacher.blocks[0]) for _ in range(4)]);return teacher
 def test_native_attention_is_distinct_trainable_and_exact(self):
  m=importlib.import_module('depth_as_time.native_attention_importance');t=cs.torch;teacher=self.teacher();before=copy.deepcopy(teacher.state_dict());model=m.NativeAttentionImportance(teacher,0,5,2)
  g=m.initialization_gate(model,teacher);self.assertEqual(g['unique_attention_sets'],12)
  for i,b in enumerate(model.backbone.blocks):
   self.assertIs(b.mlp,model.backbone.blocks[0 if i==0 else 5].mlp)
   for part in ['attn_qkv','attn_out']:
    self.assertIsNot(getattr(b,part),getattr(teacher.blocks[i],part))
    for k,p in getattr(b,part).named_parameters():self.assertTrue(p.requires_grad);self.assertTrue(t.equal(p,getattr(teacher.blocks[i],part).state_dict()[k]))
  from depth_as_time.refine_component_ema import assert_exact
  assert_exact(teacher.state_dict(),before)
 def test_checkpoint_restores_untied_attention_and_one_mlp_exception(self):
  m=importlib.import_module('depth_as_time.native_attention_importance');t=cs.torch;teacher=self.teacher();a=m.NativeAttentionImportance(teacher,0,5,2);b=m.NativeAttentionImportance(teacher,0,5,2)
  from depth_as_time.refine_component_ema import assert_exact
  oa=t.optim.Adam([p for p in a.parameters() if p.requires_grad],lr=1e-4);ob=t.optim.Adam([p for p in b.parameters() if p.requires_grad],lr=1e-4);ga=t.Generator().manual_seed(1);gb=t.Generator().manual_seed(1)
  def step(model,opt,g):
   opt.zero_grad();loss=sum((p*t.randn(p.shape,generator=g)).sum() for p in model.parameters() if p.requires_grad);loss.backward();opt.step()
  for _ in range(5):step(a,oa,ga)
  for _ in range(2):step(b,ob,gb)
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'last.pt';meta={'architecture':'native_attention_mlp_importance_v1'};cs.save_checkpoint(path,b,ob,gb,2,[],meta)
   c=m.NativeAttentionImportance(teacher,0,5,2);oc=t.optim.Adam([p for p in c.parameters() if p.requires_grad],lr=1e-4);gc=t.Generator();cs.load_checkpoint(path,c,oc,gc,meta)
   for _ in range(3):step(c,oc,gc)
   assert_exact(a.state_dict(),c.state_dict());assert_exact(oa.state_dict(),oc.state_dict());assert_exact(ga.get_state(),gc.get_state());self.assertIsNot(c.backbone.blocks[0].mlp,c.backbone.blocks[8].mlp)


class BundleTests(unittest.TestCase):
 def test_bundles_fixed_comparison_and_rejects_changed_teacher(self):
  import json,os,subprocess,sys
  import numpy as np
  repository=Path.cwd()
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory)/'depth_as_time/results/continuation_20261103';root.mkdir(parents=True)
   y=np.ones((256,2),dtype=np.int64)
   cov=dict(y=y,commit=np.full_like(y,7),confidence=np.full(y.shape,.8))
   np.savez(root/'commit_lm1b_seed20261117.npz',**cov)
   for stem,name,pred in [('native_attention_seed1','mlp_anchor6',y),('native_attention_importance_seed1','mlp_anchor0',y+1)]:
    row={'training_seed':1,'step':10000,'parameters':{'whole_model':85040186,'blocks':37830144,'trainable':37830144},'per_sequence_agreement':(pred==y).mean(1).tolist(),'per_sequence_kl':[1. if name=='mlp_anchor6' else 2.]*256}
    data={'args':{'seed':20261117,'n':256,'batch_size':8},'models':{name:row},'teacher':{},'tokenizer':'test'}
    (root/f'{stem}_10000.json').write_text(json.dumps(data));np.savez(root/f'{stem}_10000_{name}.npz',teacher_tokens=y,student_tokens=pred)
   env=dict(os.environ,PYTHONPATH=str(repository)+os.pathsep+os.environ.get('PYTHONPATH',''))
   run=subprocess.run([sys.executable,'-m','depth_as_time.bundle_native_attention_importance','--step','10000'],cwd=directory,env=env,capture_output=True,text=True)
   self.assertEqual(run.returncode,0,run.stderr)
   out=json.loads((root/'native_attention_importance_matched_10000.json').read_text())
   self.assertEqual(out['native6_minus_native0']['agreement']['difference'],1.)
   # Use the other budget to exercise actual teacher-array rejection without output overwrite.
   for stem,name in [('native_attention_seed1','mlp_anchor6'),('native_attention_importance_seed1','mlp_anchor0')]:
    d=json.loads((root/f'{stem}_10000.json').read_text());d['models'][name]['step']=3000;(root/f'{stem}_3000.json').write_text(json.dumps(d))
    np.savez(root/f'{stem}_3000_{name}.npz',teacher_tokens=y+(name=='mlp_anchor0'),student_tokens=y)
   run=subprocess.run([sys.executable,'-m','depth_as_time.bundle_native_attention_importance','--step','3000'],cwd=directory,env=env,capture_output=True,text=True)
   self.assertNotEqual(run.returncode,0)

if __name__=='__main__':unittest.main()
