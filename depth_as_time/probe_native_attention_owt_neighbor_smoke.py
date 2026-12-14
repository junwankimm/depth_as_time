"""Bounded real-model OWT5 gates; deterministic backward is diagnostic only."""
import argparse,inspect,json,os,tempfile
from pathlib import Path
from depth_as_time import component_share as cs,native_attention_owt_neighbor as N,refine_component_ema as R

def main():
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 import flash_attn
 root=Path('/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103')
 original=flash_attn.flash_attn_qkvpacked_func
 assert inspect.signature(original).parameters['deterministic'].default is False
 def deterministic(*args,**kwargs):
  kwargs['deterministic']=True
  return original(*args,**kwargs)
 with tempfile.TemporaryDirectory(prefix='owt_neighbor5_smoke_',dir=root) as scratch:
  scratch=Path(scratch)
  try:
   flash_attn.flash_attn_qkvpacked_func=deterministic
   for arm,steps,resume in [('uninterrupted',8,False),('resumed',3,False),('resumed',8,True)]:
    N.train(argparse.Namespace(teacher='FMLM-B-OWT',steps=steps,seed=1,eval_n=8,checkpoint_every=100,log_every=2,out=scratch/arm,resume=resume,command='train'))
   a=t.load(scratch/'uninterrupted/mlp_anchor5/last.pt',map_location='cpu',weights_only=False)
   b=t.load(scratch/'resumed/mlp_anchor5/last.pt',map_location='cpu',weights_only=False)
   for k in ('trainable','optimizer','generator','step','metadata'):R.assert_exact(a[k],b[k])
   for x,y in zip(a['curve'],b['curve']):
    for k in ('step','loss','hidden','kl','grad_norm'):R.assert_exact(x[k],y[k])
   gate=json.loads((scratch/'uninterrupted/mlp_anchor5/initialization_gate.json').read_text())
   fold=json.loads((scratch/'uninterrupted/fold_gate.json').read_text())
   warm=sorted(x['step_seconds'] for x in a['curve'][1:])
  finally:flash_attn.flash_attn_qkvpacked_func=original
  N.evaluate(argparse.Namespace(run=scratch/'uninterrupted',variant='mlp_anchor5',checkpoint_name='checkpoint_step8.pt',n=8,reference=root/'owt_native_seed1_10000.json',quality=False,out=root/'native_attention_owt_neighbor_smoke_eval.json'))
  result={'initialization':gate,'fold':fold,'exact_8_vs_3_plus_5':True,'median_warm_step_seconds':warm[len(warm)//2],
   'diagnostic_only_deterministic_backward':True,'full_training_default_unchanged':True,'ephemeral_smoke_states_removed':True,
   'source_sha256':R.file_hash(Path(__file__)),'slurm_job_id':os.environ['SLURM_JOB_ID']}
 R.atomic_json(result,root/'native_attention_owt_neighbor_smoke_gate.json');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
