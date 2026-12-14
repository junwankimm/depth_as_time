"""Late fixed-decay EMA alongside an unchanged raw component-sharing trajectory.

A new run preserves the source weights, Adam, noise RNG, step and history. EMA
starts at this fork; it does not reconstruct historical averages. Raw+EMA state
resumes atomically. Separate evaluation-only exports contain no optimizer/RNG.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
try:
 import torch
except ModuleNotFoundError:
 torch=None


def validate_config(decay,updates):
 if not math.isfinite(decay) or not 0<=decay<1 or updates<=0:
  raise ValueError('Need finite EMA decay in [0,1) and positive update count')


def validate_spec(saved,requested):
 if saved!=requested:raise ValueError('Refinement resume specification changed')


def require_training_payload(payload):
 if payload.get('artifact_type')=='evaluation_only' or payload.get('metadata',{}).get('evaluation_only'):
  raise ValueError('An evaluation-only weight export cannot resume training')


def unique_trainable(model):
 return {n:p for n,p in model.named_parameters() if p.requires_grad}


def trainable_state(model):
 return {n:p.detach().cpu().clone() for n,p in unique_trainable(model).items()}


def assert_exact(a,b):
 if torch.is_tensor(a):
  if not torch.is_tensor(b) or a.dtype!=b.dtype or not torch.equal(a.cpu(),b.cpu()):
   raise AssertionError('Tensor states differ')
 elif isinstance(a,dict):
  if a.keys()!=b.keys():raise AssertionError('State keys differ')
  for k in a:assert_exact(a[k],b[k])
 elif isinstance(a,(tuple,list)):
  if type(a)!=type(b) or len(a)!=len(b):raise AssertionError('State sequences differ')
  for x,y in zip(a,b):assert_exact(x,y)
 elif a!=b:raise AssertionError('State values differ')


class EMA:
 def __init__(self,model,decay):
  validate_config(decay,1)
  self.parameters=unique_trainable(model)
  self.decay=float(decay);self.updates=0
  self.shadow={n:p.detach().float().clone() for n,p in self.parameters.items()}
 def update(self):
  with torch.no_grad():
   for n,p in self.parameters.items():self.shadow[n].mul_(self.decay).add_(p.detach().float(),alpha=1-self.decay)
  self.updates+=1
 def state_dict(self):
  return {'decay':self.decay,'updates':self.updates,
          'shadow':{n:s.detach().cpu().clone() for n,s in self.shadow.items()}}
 def load_state_dict(self,state):
  if state['decay']!=self.decay or not isinstance(state['updates'],int) or state['updates']<0:
   raise ValueError('EMA decay/update state mismatch')
  if state['shadow'].keys()!=self.shadow.keys():raise ValueError('EMA names mismatch')
  for n,s in state['shadow'].items():
   if s.shape!=self.shadow[n].shape or s.dtype!=torch.float32:raise ValueError('EMA shape/dtype mismatch')
  with torch.no_grad():
   for n,s in state['shadow'].items():self.shadow[n].copy_(s)
  self.updates=state['updates']


def atomic_save(payload,path):
 path=Path(path);temporary=path.with_name(path.name+'.tmp')
 torch.save(payload,temporary);os.replace(temporary,path)


def atomic_json(payload,path):
 path=Path(path);temporary=path.with_name(path.name+'.tmp')
 temporary.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)


def checkpoint_payload(model,optimizer,generator,step,curve,metadata,ema,spec):
 return {'artifact_type':'raw_and_ema_refinement_state','trainable':trainable_state(model),
         'optimizer':optimizer.state_dict(),'generator':generator.get_state(),'step':step,
         'curve':curve,'metadata':metadata,'ema':ema.state_dict(),'refinement_spec':spec}


def restore_raw(payload,model,optimizer,generator,metadata):
 require_training_payload(payload)
 from depth_as_time.experiments.sharing.mlp_only.eval_component_share import checked_metadata
 checked_metadata(metadata,payload['metadata'])
 params=unique_trainable(model)
 if params.keys()!=payload['trainable'].keys():raise ValueError('Raw parameter names mismatch')
 for n,p in params.items():
  if p.shape!=payload['trainable'][n].shape:raise ValueError('Raw parameter shape mismatch')
 if 'optimizer' not in payload or 'generator' not in payload:raise ValueError('Missing raw optimizer/RNG')
 with torch.no_grad():
  for n,p in params.items():p.copy_(payload['trainable'][n])
 optimizer.load_state_dict(payload['optimizer']);generator.set_state(payload['generator'])


def export_payload(model,ema,step,metadata,spec,view):
 if view not in ('raw','ema'):raise ValueError('Unknown weight view')
 weights=trainable_state(model) if view=='raw' else ema.state_dict()['shadow']
 return {'artifact_type':'evaluation_only','trainable':weights,'step':step,
         'metadata':{**metadata,'evaluation_only':True,'weight_view':view,
                     'ema_decay':ema.decay,'ema_updates':ema.updates},'refinement_spec':spec}


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_views(out,variant,model,ema,step,metadata,spec):
 records={}
 for view in ('raw','ema'):
  directory=out/view/variant;directory.mkdir(parents=True,exist_ok=True)
  payload=export_payload(model,ema,step,metadata,spec,view);path=directory/'evaluation.pt'
  if path.exists():assert_exact(torch.load(path,map_location='cpu',weights_only=False),payload)
  else:atomic_save(payload,path)
  manifest=directory/'metadata.json'
  if manifest.exists():validate_spec(json.loads(manifest.read_text()),payload['metadata'])
  else:atomic_json(payload['metadata'],manifest)
  records[view]={'path':str(path),'sha256':file_hash(path),'evaluation_only':True}
 return records


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',type=Path,required=True)
 p.add_argument('--source-checkpoint',default='checkpoint_step100000.pt')
 p.add_argument('--variant',choices=('anchor6','anchor7'),required=True)
 p.add_argument('--updates',type=int,default=5000)
 p.add_argument('--decay',type=float,default=.999)
 p.add_argument('--checkpoint-every',type=int,default=1000)
 p.add_argument('--log-every',type=int,default=1000)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--resume',action='store_true')
 a=p.parse_args();validate_config(a.decay,a.updates)
 if min(a.checkpoint_every,a.log_every)<=0:raise ValueError('Checkpoint/log intervals must be positive')
 if not os.environ.get('SLURM_JOB_ID') or torch is None or not torch.cuda.is_available():
  raise RuntimeError('CUDA computation requires the Slurm container')
 from depth_as_time.lib import lens
 from depth_as_time.experiments.sharing.mlp_only.component_share import ComponentShared,distill_loss,fold_gate
 from depth_as_time.experiments.sharing.mlp_only.eval_component_share import checked_metadata
 source=a.source/a.variant/a.source_checkpoint
 original=torch.load(source,map_location='cpu',weights_only=False);require_training_payload(original)
 manifest=json.loads((a.source/a.variant/'metadata.json').read_text())
 metadata=checked_metadata(manifest,original['metadata'])
 if metadata['variant']!=a.variant:raise ValueError('Source variant mismatch')
 metadata.setdefault('hidden_weight',1.)
 spec={'source':str(source.resolve()),'source_sha256':file_hash(source),'source_step':original['step'],
       'variant':a.variant,'updates':a.updates,'decay':a.decay,'decay_warmup':False,
       'ema_initialization':'FP32 source raw trainable weights; no historical EMA',
       'code_sha256':{str(q):file_hash(q) for q in (Path(__file__).resolve(),Path(lens.__file__).resolve(),
                      Path(__file__).resolve().with_name('component_share.py'))}}
 directory=a.out/a.variant
 if a.resume:
  state=torch.load(directory/'last.pt',map_location='cpu',weights_only=False);require_training_payload(state)
  validate_spec(state['refinement_spec'],spec)
  if state['step']-spec['source_step']!=state['ema']['updates']:raise ValueError('EMA count differs from raw steps')
 else:
  directory.mkdir(parents=True,exist_ok=False);state=original
 torch.manual_seed(metadata['seed'])
 teacher=lens.load_backbone(metadata['teacher'],'cuda').eval().requires_grad_(False)
 info={'vocab':teacher.vocab_size,'length':teacher.config.model.length}
 if info!={k:metadata[k] for k in info}:raise ValueError('Source teacher dimensions mismatch')
 gate=fold_gate(teacher,info,metadata['batch_size'],metadata['seed']+900001,metadata['eval_batch_size'])
 model=ComponentShared(teacher,a.variant,donor=metadata['donor'],fold_batch_size=metadata['fold_batch_size'],
                       anchor_init=metadata.get('anchor_init','own'),anchor_source=metadata.get('anchor_source'))
 params=list(unique_trainable(model).values())
 if any(q.dtype!=torch.float32 for q in params):raise ValueError('Expected FP32 trainable master weights')
 optimizer=torch.optim.Adam(params,lr=metadata['lr'])
 generator=torch.Generator(device='cuda')
 restore_raw(state,model,optimizer,generator,metadata)
 # Loading optimizer state must preserve the requested constant historical LR.
 if any(group['lr']!=metadata['lr'] for group in optimizer.param_groups):raise ValueError('Source Adam LR mismatch')
 ema=EMA(model,a.decay)
 if a.resume:ema.load_state_dict(state['ema'])
 else:
  assert_exact(original['trainable'],trainable_state(model))
  assert_exact(original['optimizer'],optimizer.state_dict())
  assert_exact(original['generator'],generator.get_state())
  atomic_json({'exact_source_weights_adam_rng':True,'source_step':original['step'],
               'source_sha256':spec['source_sha256'],'fold_gate':gate,
               'unique_trainable_tensors':len(params),'ema_updates':0,
               'job_id':os.environ['SLURM_JOB_ID']},directory/'source_gate.json')
  atomic_json(spec,directory/'refinement_spec.json');atomic_json(metadata,directory/'metadata.json')
 step,curve=state['step'],state['curve']
 target=spec['source_step']+a.updates
 if not spec['source_step']<=step<=target:raise ValueError('Saved raw step outside refinement interval')
 if not a.resume:atomic_save(checkpoint_payload(model,optimizer,generator,step,curve,metadata,ema,spec),directory/'last.pt')
 del original,state
 started=time.monotonic()
 for step in range(step+1,target+1):
  z=torch.randn(metadata['batch_size'],info['length'],info['vocab'],device='cuda',generator=generator)
  optimizer.zero_grad(set_to_none=True)
  loss,hidden,kl=distill_loss(model,teacher,z,metadata['lam'],metadata['hidden_weight'])
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite raw training loss')
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.0);optimizer.step();ema.update()
  record={'step':step,'loss':float(loss.detach()),'hidden':float(hidden.detach()),'kl':float(kl.detach()),
          'grad_norm':float(norm),'elapsed_seconds':time.monotonic()-started,'ema_updates':ema.updates}
  curve.append(record)
  if ema.updates==1 or ema.updates%a.log_every==0:print(a.variant,json.dumps(record),flush=True)
  if ema.updates%a.checkpoint_every==0 or step==target:
   atomic_save(checkpoint_payload(model,optimizer,generator,step,curve,metadata,ema,spec),directory/'last.pt')
   atomic_json(curve[-ema.updates:],directory/'refinement_curve.json')
 if ema.updates!=a.updates:raise ValueError('Incomplete EMA update count at export')
 exports=export_views(a.out,a.variant,model,ema,target,metadata,spec)
 result={'job_id':os.environ['SLURM_JOB_ID'],'step':target,'ema_updates':ema.updates,
         'decay':ema.decay,'initial_shadow_weight':ema.decay**ema.updates,
         'raw_state_sha256':file_hash(directory/'last.pt'),'exports':exports,
         'rng_sha256':hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest()}
 atomic_json(result,directory/'completion.json');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
