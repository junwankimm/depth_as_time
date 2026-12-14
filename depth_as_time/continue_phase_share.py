"""Exact continuation of a fixed phase model; archive each requested interval.

The original phase constructor, recipe and metadata remain unchanged. This driver
adds explicit execution provenance and immutable intermediate checkpoints only.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
from depth_as_time import component_share as cs,phase_share as P,refine_component_ema as R


def save(path,model,optimizer,generator,step,curve,metadata,spec):
 state={'trainable':R.trainable_state(model),'optimizer':optimizer.state_dict(),'generator':generator.get_state(),
        'step':step,'curve':curve,'metadata':metadata,'continuation_provenance':spec}
 R.atomic_save(state,path);archive=path.with_name(f'checkpoint_step{step}.pt')
 if archive.exists():raise FileExistsError(archive)
 os.link(path,archive)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--variant',choices=('phase6','phase4'),required=True)
 p.add_argument('--steps',type=int,default=10000);p.add_argument('--checkpoint-every',type=int,default=1000);p.add_argument('--log-every',type=int,default=1000);a=p.parse_args()
 t=cs.torch
 if not os.environ.get('SLURM_JOB_ID') or t is None or not t.cuda.is_available():raise RuntimeError('Slurm CUDA container required')
 if a.steps<=3000 or min(a.checkpoint_every,a.log_every)<=0:raise ValueError('Continuation must advance3k with positive intervals')
 directory=a.run/a.variant;metadata=json.loads((directory/'metadata.json').read_text());P.validate_phase_metadata(metadata)
 if metadata['variant']!=a.variant:raise ValueError('Phase variant mismatch')
 if P.source_hashes(metadata['teacher'])!=metadata['source_sha256']:raise ValueError('Original phase model/core/source weights changed')
 source=directory/'checkpoint_step3000.pt'
 spec={'source_checkpoint':str(source.resolve()),'source_sha256':R.file_hash(source),'source_step':3000,'target_step':a.steps,
       'architecture':metadata['architecture'],'recipe_unchanged':True,
       'execution_source_sha256':{str(q):R.file_hash(q) for q in [Path(__file__).resolve(),Path(P.__file__).resolve(),Path(cs.__file__).resolve(),Path(R.__file__).resolve()]}}
 state=t.load(directory/'last.pt',map_location='cpu',weights_only=False)
 if state['step']!=3000:R.validate_spec(state['continuation_provenance'],spec)
 if not 3000<=state['step']<a.steps:raise ValueError('Resume must advance the saved state')
 from depth_as_time import lens
 t.manual_seed(metadata['seed']);teacher=lens.load_backbone(metadata['teacher'],'cuda').eval().requires_grad_(False)
 batch=metadata['batch_size'];info={k:metadata[k] for k in ('length','vocab')}
 gate=cs.fold_gate(teacher,info,batch,metadata['seed']+900001,batch)
 model=P.PhaseShared(teacher,metadata['cut'],metadata['donor'],batch)
 if {n:list(q.shape) for n,q in model.named_parameters()}!=metadata['parameter_shapes']:raise ValueError('Phase parameter shapes changed')
 parameters=list(R.unique_trainable(model).values());optimizer=t.optim.Adam(parameters,lr=metadata['lr']);generator=t.Generator(device='cuda')
 R.restore_raw(state,model,optimizer,generator,metadata)
 R.assert_exact(state['trainable'],R.trainable_state(model));R.assert_exact(state['optimizer'],optimizer.state_dict());R.assert_exact(state['generator'],generator.get_state())
 step,curve=state['step'],state['curve'];del state
 R.atomic_json({'exact_saved_weights_adam_rng':True,'resume_step':step,'fold_gate':gate,'spec':spec,'job_id':os.environ['SLURM_JOB_ID']},directory/f'continuation_gate_from{step}_to{a.steps}.json')
 started=time.monotonic()
 for step in range(step+1,a.steps+1):
  begin=time.monotonic();z=t.randn(batch,info['length'],info['vocab'],device='cuda',generator=generator);optimizer.zero_grad(set_to_none=True)
  loss,hidden,kl=cs.distill_loss(model,teacher,z,metadata['lam'],metadata['hidden_weight'])
  if not t.isfinite(loss):raise FloatingPointError('Nonfinite phase loss')
  loss.backward();norm=t.nn.utils.clip_grad_norm_(parameters,1.)
  if not t.isfinite(norm):raise FloatingPointError('Nonfinite phase gradient')
  optimizer.step();record={'step':step,'loss':float(loss.detach()),'hidden':float(hidden.detach()),'kl':float(kl.detach()),'grad_norm':float(norm),
    'elapsed_seconds':time.monotonic()-started,'step_seconds':time.monotonic()-begin};curve.append(record)
  if step%a.log_every==0 or step==3001:print(a.variant,json.dumps(record),flush=True)
  if step%a.checkpoint_every==0 or step==a.steps:
   save(directory/'last.pt',model,optimizer,generator,step,curve,metadata,spec);cs.write_json(directory/'curve.json',curve)
 if R.file_hash(source)!=spec['source_sha256']:raise ValueError('Immutable3k source changed')
 R.atomic_json({'step':a.steps,'source3000_unchanged':True,'checkpoint_sha256':R.file_hash(directory/f'checkpoint_step{a.steps}.pt'),
   'generator_sha256':hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),'job_id':os.environ['SLURM_JOB_ID'],'spec':spec},directory/f'completion_step{a.steps}.json')

if __name__=='__main__':main()
