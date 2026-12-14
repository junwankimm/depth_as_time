"""Exact saved-state continuation of the two fixed OWT allocation cells to10k."""
import argparse,hashlib,json,os,time
from pathlib import Path
from depth_as_time import component_share as cs,native_attention_owt as N,refine_component_ema as R

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--variant',choices=('mlp_anchor4','attention_only'),required=True);a=p.parse_args()
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 directory=a.run/a.variant;metadata=json.loads((directory/'metadata.json').read_text())
 required={'teacher':'FMLM-B-OWT','seed':1,'batch_size':2,'fold_batch_size':2,'donor':3,'lr':1e-4,'lam':1.,'hidden_weight':1.,'depth':12,'variant':a.variant}
 if any(metadata.get(k)!=v for k,v in required.items()):raise ValueError('OWT continuation recipe differs')
 if a.variant=='mlp_anchor4':N.validate_phase_metadata(metadata)
 elif metadata.get('anchor_init','own')!='own' or metadata.get('anchor_source') is not None:raise ValueError('Unexpected attention-only initialization')
 hashes=N.source_hashes('FMLM-B-OWT')
 if a.variant=='mlp_anchor4' and hashes!=metadata['source_sha256']:raise ValueError('Original source code/model changed')
 source=directory/'checkpoint_step3000.pt'
 spec={'source_checkpoint':str(source.resolve()),'source_sha256':R.file_hash(source),'source_step':3000,'target_step':10000,
       'recipe_unchanged':True,'source_model_and_code_sha256':hashes,'driver_sha256':R.file_hash(Path(__file__)),'immutable_steps':[3000,5000,10000],
       'default_flash_attention_backward':True,'optimization_bitwise_repeatability_claimed':False}
 state=t.load(directory/'last.pt',map_location='cpu',weights_only=False)
 if state['step']!=3000:R.validate_spec(state['continuation_provenance'],spec)
 if not 3000<=state['step']<10000:raise ValueError('Expected3k or partial continuation below10k')
 from depth_as_time import lens
 t.manual_seed(1);teacher=lens.load_backbone('FMLM-B-OWT','cuda').eval().requires_grad_(False)
 info={k:metadata[k] for k in ('length','vocab')};fold=cs.fold_gate(teacher,info,2,900002,2)
 model=N.NativeAttentionShared(teacher,4,3,2) if a.variant=='mlp_anchor4' else cs.ComponentShared(teacher,'attention_only',donor=3,fold_batch_size=2)
 if {n:list(q.shape) for n,q in model.named_parameters()}!=metadata['parameter_shapes']:raise ValueError('Parameter shapes changed')
 parameters=list(R.unique_trainable(model).values());optimizer=t.optim.Adam(parameters,lr=1e-4);generator=t.Generator(device='cuda')
 R.restore_raw(state,model,optimizer,generator,metadata)
 R.assert_exact(state['trainable'],R.trainable_state(model));R.assert_exact(state['optimizer'],optimizer.state_dict());R.assert_exact(state['generator'],generator.get_state())
 start,curve=state['step'],state['curve'];del state
 R.atomic_json({'exact_weights_adam_generator_restore':True,'resume_step':start,'fold_gate':fold,'spec':spec,'slurm_job_id':os.environ['SLURM_JOB_ID']},directory/f'continuation_gate_from{start}_to10000.json')
 started=time.monotonic()
 for step in range(start+1,10001):
  tick=time.monotonic();z=t.randn(2,info['length'],info['vocab'],device='cuda',generator=generator);optimizer.zero_grad(set_to_none=True)
  loss,hidden,kl=cs.distill_loss(model,teacher,z,1.,1.)
  if not t.isfinite(loss):raise FloatingPointError('Nonfinite continuation objective')
  loss.backward();norm=t.nn.utils.clip_grad_norm_(parameters,1.)
  if not t.isfinite(norm):raise FloatingPointError('Nonfinite continuation gradient')
  optimizer.step();curve.append({'step':step,'loss':float(loss.detach()),'hidden':float(hidden.detach()),'kl':float(kl.detach()),'grad_norm':float(norm),
    'elapsed_seconds':time.monotonic()-started,'step_seconds':time.monotonic()-tick})
  if step==start+1 or step%1000==0:print(a.variant,json.dumps(curve[-1]),flush=True)
  if step%1000==0:
   payload={'trainable':R.trainable_state(model),'optimizer':optimizer.state_dict(),'generator':generator.get_state(),'step':step,'curve':curve,'metadata':metadata,'continuation_provenance':spec}
   R.atomic_save(payload,directory/'last.pt');cs.write_json(directory/'curve.json',curve)
   if step in (5000,10000):
    archive=directory/f'checkpoint_step{step}.pt'
    if archive.exists():raise FileExistsError(archive)
    os.link(directory/'last.pt',archive)
 if R.file_hash(source)!=spec['source_sha256']:raise ValueError('Immutable3k changed')
 R.atomic_json({'step':10000,'source3000_unchanged':True,'checkpoint_sha256':R.file_hash(directory/'checkpoint_step10000.pt'),
  'generator_sha256':hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),'spec':spec,'slurm_job_id':os.environ['SLURM_JOB_ID']},directory/'completion_step10000.json')

if __name__=='__main__':main()
