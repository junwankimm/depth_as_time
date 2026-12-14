"""Replace only the12 hidden hint terms with actual frozen-output-LayerNorm error.

Explicit new objective fork: identical source weights, Adam, noise, LR and KL.
Observed raw-energy concentration motivates the test; quality causality is unproven.
"""
import argparse,json,os,time
from pathlib import Path
try:
 import torch
except ModuleNotFoundError:
 torch=None
from depth_as_time import refine_component_ema as R
METRIC='actual_frozen_output_layernorm_relative_mse'


def hidden_terms(hidden,teacher_hidden,student_norm,teacher_norm):
 if len(hidden)!=len(teacher_hidden) or not hidden:raise ValueError('Need paired nonempty hidden layers')
 raw=[];normalized=[]
 for h,t in zip(hidden,teacher_hidden):
  h,t=h.float(),t.detach().float()
  raw.append(((h-t).square().sum((-1,-2))/t.square().sum((-1,-2)).clamp_min(1e-12)).mean())
  x,y=student_norm(h),teacher_norm(t).detach()
  normalized.append(((x-y).square().sum((-1,-2))/y.square().sum((-1,-2)).clamp_min(1e-12)).mean())
 return sum(raw)/len(raw),sum(normalized)/len(normalized)


def distill_loss(student,teacher,z):
 from depth_as_time import lens
 with torch.no_grad():
  states,c=lens.hidden_states(teacher,z,0.,1.);target=lens.readout(teacher,states[-1],c)
 logp,hidden=student(z,return_hidden=True)
 if len(hidden)!=12:raise ValueError('Prespecified12-layer hint required')
 raw,normalized=hidden_terms(hidden,states[1:],student.backbone.output_layer.norm_final,teacher.output_layer.norm_final)
 kl=(target.exp()*(target-logp)).sum(-1).mean()
 return normalized+kl,raw,normalized,kl


def payload(model,optimizer,generator,step,curve,metadata,spec):
 return {'artifact_type':'normalized_hint_refinement_state','trainable':R.trainable_state(model),
  'optimizer':optimizer.state_dict(),'generator':generator.get_state(),'step':step,'curve':curve,'metadata':metadata,'refinement_spec':spec}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',type=Path,required=True);p.add_argument('--source-checkpoint',default='checkpoint_step100000.pt')
 p.add_argument('--variant',choices=('anchor6',),default='anchor6');p.add_argument('--updates',type=int,default=5000)
 p.add_argument('--stop-after-updates',type=int);p.add_argument('--checkpoint-every',type=int,default=1000)
 p.add_argument('--log-every',type=int,default=1000);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true')
 a=p.parse_args()
 if min(a.updates,a.checkpoint_every,a.log_every)<=0:raise ValueError('Positive updates and intervals required')
 if a.stop_after_updates is not None and not 0<a.stop_after_updates<=a.updates:raise ValueError('Invalid planned stop')
 if not os.environ.get('SLURM_JOB_ID') or torch is None or not torch.cuda.is_available():raise RuntimeError('Slurm CUDA container required')
 from depth_as_time import lens
 from depth_as_time.component_share import ComponentShared,fold_gate
 from depth_as_time.eval_component_share import checked_metadata
 source=a.source/a.variant/a.source_checkpoint;original=torch.load(source,map_location='cpu',weights_only=False);R.require_training_payload(original)
 original_metadata=checked_metadata(json.loads((a.source/a.variant/'metadata.json').read_text()),original['metadata'])
 original_metadata.setdefault('hidden_weight',1.)
 if any(original_metadata[k]!=v for k,v in {'variant':'anchor6','lr':1e-4,'lam':1.,'hidden_weight':1.,'batch_size':8,'fold_batch_size':8}.items()):raise ValueError('Source differs from prespecified protocol')
 metadata={**original_metadata,'hidden_metric':METRIC,'hint_coefficient':1.}
 spec={'source':str(source.resolve()),'source_sha256':R.file_hash(source),'source_step':original['step'],'updates':a.updates,'hidden_metric':METRIC,'coefficient':1.,'layers':12,
       'code_sha256':{str(q):R.file_hash(q) for q in (Path(__file__).resolve(),Path(lens.__file__).resolve(),Path(__file__).with_name('component_share.py').resolve(),Path(R.__file__).resolve())}}
 directory=a.out/a.variant
 if a.resume:
  state=torch.load(directory/'last.pt',map_location='cpu',weights_only=False);R.validate_spec(state['refinement_spec'],spec);R.require_training_payload(state)
 else:directory.mkdir(parents=True,exist_ok=False);state=original
 torch.manual_seed(metadata['seed']);teacher=lens.load_backbone(metadata['teacher'],'cuda').eval().requires_grad_(False)
 info={'vocab':teacher.vocab_size,'length':teacher.config.model.length}
 if info!={k:metadata[k] for k in info}:raise ValueError('Teacher dimensions changed')
 gate=fold_gate(teacher,info,8,metadata['seed']+900001,metadata['eval_batch_size'])
 model=ComponentShared(teacher,a.variant,donor=metadata['donor'],fold_batch_size=8,anchor_init=metadata.get('anchor_init','own'),anchor_source=metadata.get('anchor_source'))
 parameters=list(R.unique_trainable(model).values());optimizer=torch.optim.Adam(parameters,lr=1e-4);generator=torch.Generator(device='cuda')
 R.restore_raw(state,model,optimizer,generator,metadata if a.resume else original_metadata)
 if any(g['lr']!=1e-4 for g in optimizer.param_groups):raise ValueError('Source Adam learning rate changed')
 R.assert_exact(model.backbone.output_layer.norm_final.state_dict(),teacher.output_layer.norm_final.state_dict())
 if any(p.requires_grad for p in model.backbone.output_layer.parameters()):raise ValueError('Output head must remain frozen')
 if not a.resume:
  R.assert_exact(original['trainable'],R.trainable_state(model));R.assert_exact(original['optimizer'],optimizer.state_dict());R.assert_exact(original['generator'],generator.get_state())
  R.atomic_json({'exact_source_weights_adam_rng':True,'source_step':original['step'],'source_sha256':spec['source_sha256'],'fold_gate':gate,'actual_frozen_norm_weights_exact':True,'job_id':os.environ['SLURM_JOB_ID']},directory/'source_gate.json')
  R.atomic_json(metadata,directory/'metadata.json');R.atomic_json(spec,directory/'refinement_spec.json')
 step,curve=state['step'],state['curve'];target=spec['source_step']+a.updates;stop=spec['source_step']+(a.stop_after_updates or a.updates)
 if not spec['source_step']<=step<=stop<=target:raise ValueError('Invalid refinement/resume range')
 if not a.resume:R.atomic_save(payload(model,optimizer,generator,step,curve,metadata,spec),directory/'last.pt')
 del original,state
 started=time.monotonic()
 for step in range(step+1,stop+1):
  z=torch.randn(8,info['length'],info['vocab'],device='cuda',generator=generator);optimizer.zero_grad(set_to_none=True)
  loss,raw,normalized,kl=distill_loss(model,teacher,z)
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite normalized hint objective')
  loss.backward();gradnorm=torch.nn.utils.clip_grad_norm_(parameters,1.0)
  if not torch.isfinite(gradnorm):raise FloatingPointError('Nonfinite gradient norm')
  optimizer.step();updates=step-spec['source_step']
  record={'step':step,'loss':float(loss.detach()),'hidden':float(raw.detach()),'raw_hint':float(raw.detach()),'normalized_hint':float(normalized.detach()),'kl':float(kl.detach()),'grad_norm':float(gradnorm),'elapsed_seconds':time.monotonic()-started}
  curve.append(record)
  if updates==1 or updates%a.log_every==0:print(a.variant,json.dumps(record),flush=True)
  if updates%a.checkpoint_every==0 or step==stop:
   R.atomic_save(payload(model,optimizer,generator,step,curve,metadata,spec),directory/'last.pt');R.atomic_json(curve[-updates:],directory/'refinement_curve.json')
 if step==target:
  archive=directory/f'checkpoint_step{step}.pt'
  if archive.exists():raise FileExistsError(archive)
  R.atomic_save(payload(model,optimizer,generator,step,curve,metadata,spec),archive)
  if R.file_hash(source)!=spec['source_sha256']:raise ValueError('Source checkpoint changed')
  R.atomic_json({'step':step,'updates':a.updates,'source_unchanged':True,'checkpoint_sha256':R.file_hash(archive),'job_id':os.environ['SLURM_JOB_ID']},directory/'completion.json')
 else:print(f'Planned resumable stop at{step} of{target}',flush=True)

if __name__=='__main__':main()
