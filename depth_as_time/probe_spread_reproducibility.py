"""Diagnose repeated OWT backward variability without changing training recipe."""
import argparse,hashlib,json,os
from pathlib import Path
from depth_as_time import component_share as cs,phase_share as P,spread_share as S,refine_component_ema as R

def main():
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 from depth_as_time import lens
 import flash_attn
 root=Path('depth_as_time/results/continuation_20261103')
 parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=root/'spread_reproducibility_diagnostic.json');out=parser.parse_args().out
 if out.exists():raise FileExistsError(out)
 t.manual_seed(0);teacher=lens.load_backbone('FMLM-B-OWT','cuda').eval().requires_grad_(False)
 gen=t.Generator(device='cuda').manual_seed(0);z=t.randn(2,teacher.config.model.length,teacher.vocab_size,device='cuda',generator=gen)
 original=flash_attn.flash_attn_qkvpacked_func;records={}
 try:
  for name,factory in [('spread',lambda:S.SpreadShared(teacher,2)),('phase',lambda:P.PhaseShared(teacher,4,3,2)),('native',lambda:cs.ComponentShared(teacher,'anchor4',donor=3,fold_batch_size=2))]:
   model=factory();params=R.unique_trainable(model);modes={}
   for mode in ('default','deterministic_diagnostic_only'):
    if mode=='default':flash_attn.flash_attn_qkvpacked_func=original
    else:
     def deterministic(*args,**kwargs):
      kwargs['deterministic']=True
      return original(*args,**kwargs)
     flash_attn.flash_attn_qkvpacked_func=deterministic
    runs=[];reference=None
    for repeat in range(3):
     model.zero_grad(set_to_none=True);loss,hidden,kl=cs.distill_loss(model,teacher,z,1.,1.);loss.backward()
     gradients={n:p.grad.detach().clone() for n,p in params.items()}
     if reference is None:reference=gradients
     comparison={}
     for n,g in gradients.items():
      ref=reference[n];diff=g.float()-ref.float()
      comparison[n]={'exact':bool(t.equal(g,ref)),'max_abs':float(diff.abs().max()),'relative_l2':float(diff.norm()/ref.float().norm().clamp_min(1e-30))}
     difference_energy=sum((gradients[n].double()-reference[n].double()).square().sum() for n in gradients)
     reference_energy=sum(g.double().square().sum() for g in reference.values())
     runs.append({'repeat':repeat,'loss':float(loss),'hidden':float(hidden),'kl':float(kl),'grad_norm':float(t.stack([g.float().norm().square() for g in gradients.values()]).sum().sqrt()),
      'gradient_total_difference_l2':float(difference_energy.sqrt()),'gradient_total_relative_l2':float((difference_energy/reference_energy.clamp_min(1e-30)).sqrt()),
      'gradient_comparison_to_repeat0':comparison})
    modes[mode]=runs
   records[name]=modes;del model,params,reference,gradients
 finally:flash_attn.flash_attn_qkvpacked_func=original
 a=t.load(root/'spread_smoke_uninterrupted/spread4/checkpoint_step0.pt',map_location='cpu',weights_only=False)
 b=t.load(root/'spread_smoke_resumed/spread4/checkpoint_step0.pt',map_location='cpu',weights_only=False)
 for k in ('trainable','optimizer','generator','metadata'):R.assert_exact(a[k],b[k])
 path=root/'spread_smoke_resumed/spread4/checkpoint_step3.pt';state=t.load(path,map_location='cpu',weights_only=False)
 model=S.SpreadShared(teacher,2);opt=t.optim.Adam(R.unique_trainable(model).values(),lr=1e-4);g=t.Generator(device='cuda')
 step,curve=cs.load_checkpoint(path,model,opt,g,state['metadata'])
 R.assert_exact(state['trainable'],R.trainable_state(model));R.assert_exact(state['optimizer'],opt.state_dict());R.assert_exact(state['generator'],g.get_state());assert step==3
 result={'protocol':'Same exact initial inputs and weights; three independent backwards without updates. Deterministic FlashAttention is diagnostic only, never training. Native and phase comparators included.','repeated_backward':records,'fresh_initialization_weights_adam_rng_exact':True,'serialized_step3_restore_weights_adam_rng_exact':True,'source_sha256':R.file_hash(Path(__file__)),'job_id':os.environ['SLURM_JOB_ID']}
 R.atomic_json(result,out)
 for name,modes in records.items():
  for mode,runs in modes.items():
   diffs=[v for run in runs[1:] for v in run['gradient_comparison_to_repeat0'].values()]
   print(name,mode,'all_exact',all(x['exact'] for x in diffs),'max_abs',max(x['max_abs'] for x in diffs),'max_relative_l2',max(x['relative_l2'] for x in diffs),flush=True)

if __name__=='__main__':main()
