"""Fixed OWT5 3k/10k execution and common-training-noise verification."""
import argparse,hashlib,inspect,json,os
from pathlib import Path
from depth_as_time import native_attention_owt_neighbor as N,component_share as cs,refine_component_ema as R

def main():
 import flash_attn
 assert inspect.signature(flash_attn.flash_attn_qkvpacked_func).parameters['deterministic'].default is False
 t=cs.torch;r=Path('/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103');out=r/'native_attention_owt_neighbor_seed1';directory=out/'mlp_anchor5';gates={}
 for target in (3000,10000):
  last=directory/'last.pt';current=0
  if last.exists():current=int(t.load(last,map_location='cpu',weights_only=False)['step'])
  if current<target:
   N.train(argparse.Namespace(teacher='FMLM-B-OWT',steps=target,seed=1,eval_n=64,checkpoint_every=1000,log_every=1000,out=out,resume=last.exists(),command='train'))
  own=directory/f'checkpoint_step{target}.pt';primary=r/'native_attention_owt_seed1/mlp_anchor4'/f'checkpoint_step{target}.pt'
  a=t.load(own,map_location='cpu',weights_only=False);b=t.load(primary,map_location='cpu',weights_only=False)
  N.validate_phase_metadata(a['metadata']);assert a['step']==b['step']==target
  for k in ('teacher','seed','batch_size','fold_batch_size','lr','lam','hidden_weight','dropout'):
   assert a['metadata'][k]==b['metadata'][k],k
  assert a['metadata']['seed']==1 and a['metadata']['batch_size']==2
  R.assert_exact(a['generator'],b['generator'])
  gates[str(target)]={'step':target,'training_generator_exact_primary4':True,'checkpoint_sha256':R.file_hash(own),'primary_checkpoint_sha256':R.file_hash(primary),'generator_sha256':hashlib.sha256(a['generator'].numpy().tobytes()).hexdigest()}
  R.atomic_json({'gates':gates,'scientific_flashattention_default_backward':True,'bitwise_optimization_repeatability_claimed':False,'job_id':os.environ['SLURM_JOB_ID']},r/'native_attention_owt_neighbor_training_gate.json')
  del a,b
if __name__=='__main__':main()
