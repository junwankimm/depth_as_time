"""Real-model exact-resume diagnostic; deterministic backward NEVER used in full training."""
import argparse,json,os
from pathlib import Path
from depth_as_time import component_share as cs,spread_share as S,refine_component_ema as R

def main():
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 import flash_attn
 root=Path('depth_as_time/results/continuation_20261103')
 original=flash_attn.flash_attn_qkvpacked_func
 def deterministic(*args,**kwargs):
  kwargs['deterministic']=True
  return original(*args,**kwargs)
 try:
  flash_attn.flash_attn_qkvpacked_func=deterministic
  for arm,steps,resume in [('uninterrupted',8,False),('resumed',3,False),('resumed',8,True)]:
   S.train(argparse.Namespace(teacher='FMLM-B-OWT',steps=steps,seed=0,eval_n=8,checkpoint_every=2,log_every=2,
      out=root/f'spread_deterministic_diagnostic_{arm}',resume=resume,command='train'))
 finally:flash_attn.flash_attn_qkvpacked_func=original
 a=t.load(root/'spread_deterministic_diagnostic_uninterrupted/spread4/last.pt',map_location='cpu',weights_only=False)
 b=t.load(root/'spread_deterministic_diagnostic_resumed/spread4/last.pt',map_location='cpu',weights_only=False)
 for k in ('trainable','optimizer','generator','step','metadata'):R.assert_exact(a[k],b[k])
 for x,y in zip(a['curve'],b['curve']):
  for k in ('step','loss','hidden','kl','grad_norm'):R.assert_exact(x[k],y[k])
 result={'exact':True,'updates':8,'resume_after':3,'teacher':'FMLM-B-OWT','diagnostic_only':True,
  'attention_backward':'FlashAttention deterministic=True solely to isolate checkpoint correctness; default unchanged for actual matched training',
  'matched':['weights','Adam','training_generator','loss','hidden','KL','grad_norm'],'source_sha256':R.file_hash(Path(__file__)),'job_id':os.environ['SLURM_JOB_ID']}
 R.atomic_json(result,root/'spread_deterministic_real_resume_gate.json')
 S.evaluate(argparse.Namespace(run=root/'spread_deterministic_diagnostic_uninterrupted',variant='spread4',checkpoint_name='checkpoint_step8.pt',n=8,
  reference=root/'owt_quality_seed0_3000.json',quality=False,out=root/'spread_deterministic_smoke_eval.json'))
 print('Exact deterministic-diagnostic8 versus3+5 resume, default eval archivedteacher gate passed',flush=True)

if __name__=='__main__':main()
