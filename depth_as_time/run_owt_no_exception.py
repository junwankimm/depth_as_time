"""Resume-safe execution of only the declared OWT3k/10k baseline endpoints."""
import argparse,inspect,json,os
from depth_as_time import native_attention_owt_no_exception as N

def main():
 import flash_attn
 t=N.C.torch
 assert inspect.signature(flash_attn.flash_attn_qkvpacked_func).parameters['deterministic'].default is False
 out=N.ROOT/'native_attention_owt_no_exception_seed1';directory=out/N.VARIANT
 for target in [3000,10000]:
  last=directory/'last.pt';current=int(t.load(last,map_location='cpu',weights_only=False)['step']) if last.exists() else -1
  if current<target:N.train(argparse.Namespace(out=out,steps=target,eval_n=64,resume=last.exists()))
  path=directory/f'checkpoint_step{target}.pt';state=t.load(path,map_location='cpu',weights_only=False)
  assert state['step']==target;N.validate_metadata(state['metadata'])
  generator=t.Generator(device='cuda');generator.set_state(state['generator']);gate=N.training_noise_gate(generator,target)
  N.C.write_json(directory/f'verified_step{target}.json',{'checkpoint_sha256':N.R.file_hash(path),'step':target,'training_noise':gate,'scientific_default_backward_unchanged':True,'job_id':os.environ['SLURM_JOB_ID'],'storage':N.storage_inventory(directory)})
  del state
if __name__=='__main__':main()
