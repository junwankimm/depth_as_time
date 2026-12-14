import tempfile,unittest
from pathlib import Path
class BundleTests(unittest.TestCase):
 def test_bundles_fixed_comparison_and_rejects_changed_teacher(self):
  import json,os,subprocess,sys
  import numpy as np
  repository=Path.cwd()
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory)/'depth_as_time/results/continuation_20261103';root.mkdir(parents=True)
   y=np.ones((256,1024),dtype=np.int64)
   cov=dict(y=y,commit=np.full_like(y,7),confidence=np.full(y.shape,.8))
   np.savez(root/'commit_owt_seed20261117.npz',**cov)
   for stem,name,pred in [('native_attention_owt_seed1','mlp_anchor4',y),('native_attention_owt_neighbor_seed1','mlp_anchor5',y+1)]:
    row={'training_seed':1,'step':10000,'parameters':{'whole_model':115374418,'blocks':37830144,'trainable':37830144},'per_sequence_agreement':(pred==y).mean(1).tolist(),'per_sequence_kl':[1. if name=='mlp_anchor4' else 2.]*256}
    cut=int(name[-1]);row.update(attention_assignment=list(range(12)),mlp_assignment=[3]*cut+[cut]+[3]*(11-cut))
    data={'args':{'seed':20261117,'n':256,'batch_size':2},'models':{name:row},'teacher':{},'tokenizer':'test'}
    (root/f'{stem}_10000.json').write_text(json.dumps(data));np.savez(root/f'{stem}_10000_{name}.npz',teacher_tokens=y,student_tokens=pred)
   env=dict(os.environ,PYTHONPATH=str(repository)+os.pathsep+os.environ.get('PYTHONPATH',''))
   run=subprocess.run([sys.executable,'-m','depth_as_time.bundle_native_attention_owt_neighbor','--step','10000'],cwd=directory,env=env,capture_output=True,text=True)
   self.assertEqual(run.returncode,0,run.stderr)
   out=json.loads((root/'native_attention_owt_neighbor_matched_10000.json').read_text())
   self.assertEqual(out['native4_minus_native5']['agreement']['difference'],1.)
   # Use the other budget to exercise actual teacher-array rejection without output overwrite.
   for stem,name in [('native_attention_owt_seed1','mlp_anchor4'),('native_attention_owt_neighbor_seed1','mlp_anchor5')]:
    d=json.loads((root/f'{stem}_10000.json').read_text());d['models'][name]['step']=3000;(root/f'{stem}_3000.json').write_text(json.dumps(d))
    np.savez(root/f'{stem}_3000_{name}.npz',teacher_tokens=y+(name=='mlp_anchor5'),student_tokens=y)
   run=subprocess.run([sys.executable,'-m','depth_as_time.bundle_native_attention_owt_neighbor','--step','3000'],cwd=directory,env=env,capture_output=True,text=True)
   self.assertNotEqual(run.returncode,0)

