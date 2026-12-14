"""Actual OWT allocation gates and deterministic-only checkpoint diagnostic."""
import argparse,inspect,json,os,time
from pathlib import Path
from depth_as_time import component_share as cs,native_attention_owt as N,refine_component_ema as R

def main():
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 import flash_attn
 from depth_as_time import lens
 root=Path('depth_as_time/results/continuation_20261103')
 teacher=lens.load_backbone('FMLM-B-OWT','cuda').eval().requires_grad_(False)
 first=N.NativeAttentionShared(teacher,4,3,2);second=cs.ComponentShared(teacher,'attention_only',donor=3,fold_batch_size=2)
 gates={'native_attention':N.initialization_gate(first,teacher),'attention_only':N.attention_only_gate(second,teacher)}
 assert gates['native_attention']['parameters']=={'whole_model':115374418,'blocks':37830144,'trainable':37830144}
 assert gates['attention_only']['parameters']=={'whole_model':136646482,'blocks':59102208,'trainable':59102208}
 del teacher,first,second;t.cuda.empty_cache()
 original=flash_attn.flash_attn_qkvpacked_func
 assert inspect.signature(original).parameters['deterministic'].default is False
 def deterministic(*args,**kwargs):
  kwargs['deterministic']=True
  return original(*args,**kwargs)
 records={}
 try:
  flash_attn.flash_attn_qkvpacked_func=deterministic
  for kind,variant in [('native_attention','mlp_anchor4'),('attention_only','attention_only')]:
   for arm,steps,resume in [('uninterrupted',8,False),('resumed',3,False),('resumed',8,True)]:
    out=root/f'owt_allocation_smoke_{kind}_{arm}'
    if kind=='native_attention':
     N.train(argparse.Namespace(teacher='FMLM-B-OWT',steps=steps,seed=1,eval_n=8,checkpoint_every=100,log_every=2,out=out,resume=resume,command='train'))
    else:
     args=['--teacher','FMLM-B-OWT','--variants','attention_only','--donor','3','--seed','1','--steps',str(steps),'--batch-size','2','--eval-batch-size','2','--eval-n','8','--checkpoint-every','100','--log-every','2','--out',str(out)]
     if resume:args.append('--resume')
     cs.main(args)
   a=t.load(root/f'owt_allocation_smoke_{kind}_uninterrupted'/variant/'last.pt',map_location='cpu',weights_only=False)
   b=t.load(root/f'owt_allocation_smoke_{kind}_resumed'/variant/'last.pt',map_location='cpu',weights_only=False)
   for k in ('trainable','optimizer','generator','step','metadata'):R.assert_exact(a[k],b[k])
   for x,y in zip(a['curve'],b['curve']):
    for k in ('step','loss','hidden','kl','grad_norm'):R.assert_exact(x[k],y[k])
   warm=sorted(x['step_seconds'] for x in a['curve'][1:]);records[kind]={'exact_8_vs_3_plus_5':True,'median_warm_step_seconds':warm[len(warm)//2]}
 finally:flash_attn.flash_attn_qkvpacked_func=original
 result={'gates':gates,'resume':records,'diagnostic_only_deterministic_backward':True,'full_training_default_unchanged':True,
  'source_sha256':R.file_hash(Path(__file__)),'slurm_job_id':os.environ['SLURM_JOB_ID']}
 R.atomic_json(result,root/'owt_allocation_smoke_gate.json')
 N.evaluate(argparse.Namespace(run=root/'owt_allocation_smoke_native_attention_uninterrupted',variant='mlp_anchor4',checkpoint_name='checkpoint_step8.pt',n=8,
  reference=root/'owt_quality_seed0_3000.json',quality=False,out=root/'owt_allocation_smoke_eval.json'))
 print('OWT two-cell mapping/count, deterministic-only resume and archivedteacher gates passed',json.dumps(records),flush=True)

if __name__=='__main__':main()
