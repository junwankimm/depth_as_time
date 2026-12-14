import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from depth_as_time.bundle_owt_no_exception import CELLS
class BundleTests(unittest.TestCase):
 def test_fixed_allocation_contrast_and_mismatched_teacher_rejection(self):
  repo=Path.cwd()
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary);yt=np.ones((256,1024),dtype=np.int64)
   for step in [3000,10000]:
    for stem,name,whole,trainable in CELLS:
     ys=yt.copy() if name=='mlp_anchor4' else yt+1;target=yt.copy()
     if step==3000 and name=='mlp_anchor5':target[0,0]=2
     row={'step':step,'training_seed':1,'teacher':'FMLM-B-OWT','donor':3,'fold_batch_size':2,'parameters':{'whole_model':whole,'blocks':trainable,'trainable':trainable},'agreement':float((ys==target).mean()),'kl':1.,'per_sequence_agreement':(ys==target).mean(1).tolist(),'per_sequence_kl':[1.]*256}
     d={'args':{'n':256,'batch_size':2,'seed':20261117},'teacher':{'entropy':0.},'models':{name:row}}
     (root/f'{stem}_{step}.json').write_text(json.dumps(d));np.savez(root/f'{stem}_{step}_{name}.npz',teacher_tokens=target,student_tokens=ys)
   env=dict(os.environ,PYTHONPATH=str(repo)+os.pathsep+os.environ.get('PYTHONPATH',''))
   for step,success in [(10000,True),(3000,False)]:
    result=subprocess.run([sys.executable,'-m','depth_as_time.bundle_owt_no_exception','--root',str(root),'--step',str(step)],env=env,capture_output=True,text=True)
    self.assertEqual(result.returncode==0,success,result.stderr)
   d=json.loads((root/'owt_no_exception_matched_10000.json').read_text())
   self.assertEqual(d['comparisons']['native4_minus_one_mlp']['agreement']['difference'],1.)
   self.assertEqual(set(d['models']),{x[1] for x in CELLS})
   self.assertFalse((root/'owt_no_exception_matched_3000_shared_mlp3.npz').exists())
if __name__=='__main__':unittest.main()
