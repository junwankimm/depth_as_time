"""Fixed native-head trajectories to ORIGINAL endpoint tokens, including failures.

Descriptive readout location, not causal MLP-role relocation or teacher-time replay.
No endpoint-correctness conditioning; final failures have NEVER depth13.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def fixed_target_profile(predictions,target):
 p,y=np.asarray(predictions),np.asarray(target)
 if p.ndim!=3 or y.shape!=(p.shape[0],p.shape[2]):raise ValueError('Need sequence,depth,token predictions and fixed targets')
 match=p==y[:,None,:]
 permanent=np.logical_and.accumulate(match[:,::-1,:],axis=1)[:,::-1,:]
 commit=np.where(permanent.any(1),permanent.argmax(1),p.shape[1])
 return match,permanent,commit


def check_tokens(actual,expected,label):
 if not np.array_equal(actual,expected):raise ValueError('Archived token mismatch: '+label)


def summarize_group(predictions,target,mask,n_boot=2000):
 match,permanent,commit=fixed_target_profile(predictions,target)
 if mask.shape!=target.shape:raise ValueError('Group mask shape mismatch')
 counts=mask.sum(1);total=int(counts.sum());depth=predictions.shape[1]
 if not total:return {'n_tokens':0,'n_sequences':0}
 weights=np.random.default_rng(20261117).multinomial(len(counts),np.full(len(counts),1/len(counts)),size=n_boot).astype(float)
 denom=weights@counts;valid=denom>0
 result={'n_tokens':total,'n_sequences':int((counts>0).sum()),
         'fixed_target_commit_counts':np.bincount(commit[mask],minlength=depth+1).tolist(),
         'never_fraction':float((commit[mask]==depth).mean())}
 for name,values in [('match',match),('permanent_match',permanent)]:
  numerator=(values&mask[:,None,:]).sum(2)
  result[name+'_probability']=(numerator.sum(0)/total).tolist()
  samples=(weights@numerator)[valid]/denom[valid,None]
  result[name+'_ci95']=np.quantile(samples,[.025,.975],axis=0).T.tolist() if len(samples) else None
 return result


def hidden_geometry(hidden,teacher):
 import torch
 h,t=hidden.float(),teacher.float();axes=tuple(range(1,h.ndim))
 hn=h.square().sum(axes);tn=t.square().sum(axes)
 mse=(h-t).square().sum(axes)/tn.clamp_min(1e-12)
 cosine=(h*t).sum(axes)/(hn*tn).sqrt().clamp_min(1e-12)
 ratio=(hn/tn.clamp_min(1e-12)).sqrt()
 return mse,cosine,ratio


NORMALIZATION_METRICS=('mean_error_term','centered_error_term','teacher_mean_fraction','student_mean_fraction',
                       'centered_relative_mse','post_norm_relative_mse','post_norm_cosine','identity_residual')

def normalization_geometry(hidden,teacher,student_norm,teacher_norm):
 import torch
 h,t=hidden.float(),teacher.float();axes=tuple(range(1,h.ndim));width=h.shape[-1]
 hm,tm=h.mean(-1,keepdim=True),t.mean(-1,keepdim=True)
 hc,tc=h-hm,t-tm;hn=h.square().sum(axes);tn=t.square().sum(axes)
 mean=width*(hm-tm).square().sum(axes)/tn.clamp_min(1e-12)
 centered=(hc-tc).square().sum(axes)/tn.clamp_min(1e-12)
 post_mse,post_cos,_=hidden_geometry(student_norm(hidden),teacher_norm(teacher))
 raw=(h-t).square().sum(axes)/tn.clamp_min(1e-12)
 return {'mean_error_term':mean,'centered_error_term':centered,
         'teacher_mean_fraction':width*tm.square().sum(axes)/tn.clamp_min(1e-12),
         'student_mean_fraction':width*hm.square().sum(axes)/hn.clamp_min(1e-12),
         'centered_relative_mse':(hc-tc).square().sum(axes)/tc.square().sum(axes).clamp_min(1e-12),
         'post_norm_relative_mse':post_mse,'post_norm_cosine':post_cos,'identity_residual':mean+centered-raw}

def capture_norm(forward,layer):
 records=[]
 hook=layer.register_forward_hook(lambda module,args,output:records.append(output.detach().clone()))
 try:result=forward()
 finally:hook.remove()
 if len(records)!=1:raise ValueError('Expected one actual frozen output-LayerNorm call')
 return result,records[0]


def capture_logits(forward,layer):
 records=[]
 hook=layer.register_forward_hook(lambda module,args,output:records.append(output.detach().float()))
 try:result=forward()
 finally:hook.remove()
 if len(records)!=1:raise ValueError('Expected exactly one native final-head call')
 return result,records[0]


def student_states(model,z):
 inputs=[]
 hook=model.backbone.blocks[0].register_forward_pre_hook(lambda module,args:inputs.append(args[0].detach().clone()))
 try:(logp,hidden),logits=capture_logits(lambda:model(z,return_hidden=True),model.backbone.output_layer)
 finally:hook.remove()
 if len(inputs)!=1:raise ValueError('Expected exactly one input-state capture')
 return logp,[inputs[0],*hidden],logits


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--run',type=Path,required=True)
 p.add_argument('--evaluations-root',type=Path,required=True)
 p.add_argument('--covariates',type=Path,required=True)
 p.add_argument('--steps',default='10000,30000,60000,100000')
 p.add_argument('--n',type=int,default=1024)
 p.add_argument('--batch-size',type=int,default=8)
 p.add_argument('--seed',type=int,default=20261117)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--normalization-diagnostic',action='store_true')
 a=p.parse_args();steps=[int(s) for s in a.steps.split(',')]
 if len(set(steps))!=len(steps) or a.n<=0 or a.batch_size<=0 or a.n%a.batch_size:raise ValueError('Use unique steps and complete positive batches')
 if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU collection requires Slurm')
 import torch
 from depth_as_time import lens
 from depth_as_time.component_share import ComponentShared,task_condition
 from depth_as_time.eval_component_share import checked_metadata
 with np.load(a.covariates) as cov:
  target=cov['y'][:a.n].copy();original_commit=cov['commit'][:a.n].copy();confidence=cov['confidence'][:a.n].copy()
 if len(target)!=a.n:raise ValueError('Requested more samples than archived covariates')
 teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False)
 length,vocab=int(teacher.config.model.length),int(teacher.vocab_size);depth=len(teacher.blocks)+1
 if depth!=13 or target.shape!=(a.n,length):raise ValueError('Expected declared13-depth LM1B instrument')
 models={};references={};provenance={}
 for step in steps:
  evaluation=a.evaluations_root/f'quality_seed1_{step}.json';manifest=json.loads(evaluation.read_text())
  if manifest['args']['seed']!=a.seed or manifest['args']['batch_size']!=a.batch_size or manifest['args']['n']<a.n:
   raise ValueError('Archived evaluation sampling convention mismatch')
  for variant in ('anchor6','anchor7'):
   key=f'{step}_{variant}';path=a.run/variant/f'checkpoint_step{step}.pt'
   ck=torch.load(path,map_location='cpu',weights_only=False)
   meta=checked_metadata(json.loads((a.run/variant/'metadata.json').read_text()),ck['metadata'])
   if ck['step']!=step or meta['variant']!=variant or meta['fold_batch_size']!=a.batch_size or meta['teacher']!='FMLM-B-LM1B':raise ValueError('Checkpoint convention mismatch')
   tokenpath=evaluation.with_name(evaluation.stem+'_'+variant+'.npz')
   with np.load(tokenpath) as arr:
    check_tokens(arr['teacher_tokens'][:a.n],target,key+' original');references[key]=arr['student_tokens'][:a.n].copy()
   model=ComponentShared(teacher,variant,donor=meta['donor'],fold_batch_size=a.batch_size,
                         anchor_init=meta.get('anchor_init','own'),anchor_source=meta.get('anchor_source'))
   params={n:q for n,q in model.named_parameters() if q.requires_grad}
   if params.keys()!=ck['trainable'].keys():raise ValueError('Checkpoint architecture mismatch')
   with torch.no_grad():
    for n,q in params.items():q.copy_(ck['trainable'][n])
   models[key]=model.eval().requires_grad_(False)
   provenance[key]={'checkpoint':str(path),'checkpoint_sha256':file_hash(path),'evaluation':str(evaluation),
                    'evaluation_sha256':file_hash(evaluation),'tokens_sha256':file_hash(tokenpath),'metadata':meta}
   del ck,params
 a.out.mkdir(parents=True,exist_ok=False)
 records={key:{'predictions':np.empty((a.n,depth,length),dtype=np.int32),
               **{m:np.empty((a.n,depth),dtype=np.float32) for m in ('relative_mse','cosine','norm_ratio')}} for key in models}
 if a.normalization_diagnostic:
  for record in records.values():
   record.update({m:np.empty((a.n,depth),dtype=np.float32) for m in NORMALIZATION_METRICS})
 original_predictions=np.empty((a.n,depth,length),dtype=np.int32)
 generator=torch.Generator(device='cuda').manual_seed(a.seed)
 with torch.no_grad():
  for start in range(0,a.n,a.batch_size):
   stop=start+a.batch_size;z=torch.randn(a.batch_size,length,vocab,device='cuda',generator=generator)
   teacher_states,c=lens.hidden_states(teacher,z,0.,1.)
   if a.normalization_diagnostic:
    (ordinary,ordinary_logits),native_teacher_norm=capture_norm(lambda:capture_logits(lambda:lens.model_logprobs(teacher,z,0.,1.),teacher.output_layer),teacher.output_layer.norm_final)
   else:ordinary,ordinary_logits=capture_logits(lambda:lens.model_logprobs(teacher,z,0.,1.),teacher.output_layer)
   teacher_tokens=[]
   for d,h in enumerate(teacher_states):
    logits=lens.readout_logits(teacher,h,c);lp=lens._logprobs(logits)
    teacher_tokens.append(lp.argmax(-1))
    if d==depth-1 and (not torch.equal(logits,ordinary_logits) or not torch.equal(lp,ordinary)):
     raise ValueError('Original final native logits/logprobs are not bitwise exact')
   if a.normalization_diagnostic and not torch.equal(teacher.output_layer.norm_final(teacher_states[-1]),native_teacher_norm):
    raise ValueError('Original actual frozen LayerNorm output differs')
   original_predictions[start:stop]=torch.stack(teacher_tokens,dim=1).cpu().numpy()
   check_tokens(original_predictions[start:stop,-1],target[start:stop],'original final')
   for key,model in models.items():
    if a.normalization_diagnostic:
     (ordinary,states,ordinary_logits),native_student_norm=capture_norm(lambda:student_states(model,z),model.backbone.output_layer.norm_final)
    else:ordinary,states,ordinary_logits=student_states(model,z)
    if not torch.equal(states[0],teacher_states[0]):raise ValueError('Frozen input state differs: '+key)
    condition=task_condition(model.backbone,a.batch_size);tokens=[];geometry=[];normalization=[]
    for d,h in enumerate(states):
     logits=lens.readout_logits(model.backbone,h,condition);lp=lens._logprobs(logits)
     tokens.append(lp.argmax(-1));geometry.append(torch.stack(hidden_geometry(h,teacher_states[d]),dim=1))
     if a.normalization_diagnostic:
      values=normalization_geometry(h,teacher_states[d],model.backbone.output_layer.norm_final,teacher.output_layer.norm_final)
      normalization.append(torch.stack([values[m] for m in NORMALIZATION_METRICS],dim=1))
     if d==depth-1 and (not torch.equal(logits,ordinary_logits) or not torch.equal(lp,ordinary)):
      raise ValueError('Compressed final native logits/logprobs are not bitwise exact: '+key)
    if a.normalization_diagnostic:
     if not torch.equal(model.backbone.output_layer.norm_final(states[-1]),native_student_norm):raise ValueError('Compressed actual frozen LayerNorm output differs: '+key)
     values=torch.stack(normalization,dim=1).cpu().numpy()
     for j,name in enumerate(NORMALIZATION_METRICS):records[key][name][start:stop]=values[:,:,j]
    predictions=torch.stack(tokens,dim=1).cpu().numpy()
    check_tokens(predictions[:,-1],references[key][start:stop],key+' final')
    check_tokens(predictions[:,0],original_predictions[start:stop,0],key+' input readout')
    records[key]['predictions'][start:stop]=predictions
    metrics=torch.stack(geometry,dim=1).cpu().numpy()
    for j,name in enumerate(('relative_mse','cosine','norm_ratio')):records[key][name][start:stop]=metrics[:,:,j]
   if start==0 or stop%128==0:print('gated trajectory samples',stop,'/',a.n,flush=True)
 _,_,recreated_commit=fixed_target_profile(original_predictions,target)
 check_tokens(recreated_commit,original_commit,'original native commitment')
 valid=~np.isin(target,[0,100,101,102,103])
 groups={'transition7':valid&(original_commit==7),'neighbors6or8':valid&np.isin(original_commit,[6,8]),
         'other':valid&~np.isin(original_commit,[6,7,8])}
 result={'protocol':'Fixed ORIGINAL endpoint-token trajectories. All original groups retained; no conditioning '
                    'on compressed final correctness. NEVER13 denotes failure to permanently match the original '
                    'token by final depth. Match and permanent-match incidence use fixed group denominators. '
                    'Native-head descriptions locate output alignment, not causal MLP-role relocation or teacher time. '
                    'Geometry is full-sequence relative hidden MSE/cosine/norm ratio, including special positions, '
                    'matching the hidden-loss normalization. Own-final commit is saved as secondary only.',
         'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
         'controls':{'all_original_and_student_archived_tokens_exact':True,'all_final_logits_and_logprobs_bitwise_exact':True,
                     'original_commit_covariates_exact':True,'student_input_state_captured_from_actual_forward':True,'frozen_input_state_and_readout_exact':True,
                     'checked_batches_per_model':a.n//a.batch_size},'job_id':os.environ['SLURM_JOB_ID'],
         'source_sha256':{str(q):file_hash(q) for q in (Path(__file__),Path(lens.__file__),a.covariates)},
         'checkpoints':provenance,'original':{name:summarize_group(original_predictions,target,mask) for name,mask in groups.items()},
         'models':{}}
 if a.normalization_diagnostic:
  result['normalization_protocol']='Actual frozen output-head LayerNorm (including learned weight). Raw error decomposes into per-token common-mean and centered error, normalized by raw teacher energy. No inference change or fitted transform.'
  result['controls']['actual_frozen_LayerNorm_outputs_bitwise_exact']=True
  result['controls']['mean_centered_identity_tolerance']={'rtol':2e-5,'atol':2e-6}
 np.savez_compressed(a.out/'original.npz',predictions=original_predictions,target=target,commit=original_commit,confidence=confidence)
 for key,record in records.items():
  if a.normalization_diagnostic:
   np.testing.assert_allclose(record['mean_error_term']+record['centered_error_term'],record['relative_mse'],rtol=2e-5,atol=2e-6)
  _,_,commit=fixed_target_profile(record['predictions'],target)
  _,_,own_commit=fixed_target_profile(record['predictions'],record['predictions'][:,-1])
  np.savez_compressed(a.out/(key+'.npz'),**record,target=target,fixed_target_commit=commit,own_final_commit=own_commit)
  result['models'][key]={'groups':{name:summarize_group(record['predictions'],target,mask) for name,mask in groups.items()},
                         'geometry_means':{m:record[m].astype(float).mean(0).tolist() for m in ('relative_mse','cosine','norm_ratio')},
                         'npz_sha256':file_hash(a.out/(key+'.npz'))}
  if a.normalization_diagnostic:
   result['models'][key]['normalization_means']={m:record[m].astype(float).mean(0).tolist() for m in NORMALIZATION_METRICS}
   result['models'][key]['mean_centered_identity_max_abs_residual']=float(np.abs(record['identity_residual']).max())
 with (a.out/'summary.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
 (a.out/'SUCCESS').touch();print(a.out/'summary.json',flush=True)

if __name__=='__main__':main()
