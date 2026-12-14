"""Fixed OWT one-MLP standard baseline preservation; unchanged original B/C references."""
import argparse,hashlib,inspect,json,os,time
from pathlib import Path
import numpy as np
from depth_as_time import owt_preservation as P

ROOT=Path('/ddn/scratch/nyu/awg4562/flm/depth_as_time/results/continuation_20261103')
CELLS=('native_attention_a','one_mlp_a','native_neighbor_a','attention_only_a')

def validate_primary(primary):
 expected={'status':'complete','generation_seed':20261229,'training_seed':1,'step':10000,'n':1024,'batch_size':2,'actual_original_a_tokens_exact':True,'original_a_first16_features_exact':True}
 if any(primary.get(k)!=v for k,v in expected.items()) or primary.get('protocol')!=P.PROTOCOL:raise ValueError('Primary sampling/protocol mismatch')
 row=primary['sets']['native_attention_a'];source=row['source'];m=source['metadata']
 expected_meta={'teacher':'FMLM-B-OWT','architecture':'native_attention_mlp_anchor_owt_v1','variant':'mlp_anchor4','cut':4,'donor':3,'seed':1,'fold_batch_size':2,'attention_assignment':list(range(12)),'mlp_assignment':[3]*4+[4]+[3]*7}
 if any(m.get(k)!=v for k,v in expected_meta.items()) or source['parameters']!={'whole_model':115374418,'blocks':37830144,'trainable':37830144}:raise ValueError('Primary architecture mismatch')
 if row['feature_metadata']['protocol']!=P.PROTOCOL or row['feature_metadata']['seed']!=20261229:raise ValueError('Primary feature protocol mismatch')

def metrics(features):
 sigma=P.calibration_bandwidth(features['calibration_c']);kernel=lambda x,y:np.exp(-P.squared_distances(x,y)/(2*sigma))
 reference=features['original_b'];rr=kernel(reference,reference);within={};cross={};rows={}
 for key in ('original_a',*CELLS):
  within[key]=kernel(features[key],features[key]);cross[key]=kernel(features[key],reference)
  rows[key]={'n':len(features[key]),'mmd2_u':P.independent_mmd(within[key],rr,cross[key])}
 first,second=CELLS[:2]
 return {'sigma2':sigma,'scores':rows,'native4_minus_one_mlp':{
  'mmd2_difference':rows[first]['mmd2_u']-rows[second]['mmd2_u'],
  'reference_conditional_paired_jackknife_se':P.conditional_contrast_se(within[first],within[second],cross[first].mean(1),cross[second].mean(1)),
  'meaning':'Negative favors native4. Paired conditional on B and C; excludes reference and training uncertainty.'}}

def generate(a):
 import torch
 from depth_as_time import component_share as cs,lens,native_attention_owt_no_exception as N,refine_component_ema as R
 from depth_as_time.eval_component_share import checked_metadata
 if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 if a.out.exists():raise FileExistsError(a.out)
 started=time.monotonic();generation=ROOT/'owt_preservation_generation_seed20261229/manifest.json';cachedpath=ROOT/'owt_preservation_features_seed20261229/summary.json'
 original=json.loads(generation.read_text());cached=json.loads(cachedpath.read_text());P.validate_sets(original)
 if cached['protocol']!=P.PROTOCOL or cached['generation_sha256']!=P.digest(generation):raise ValueError('Reference provenance changed')
 refrow=original['sets']['original_a']
 if P.digest(refrow['path'])!=refrow['sha256']:raise ValueError('Original A token archive changed')
 with np.load(refrow['path']) as arr:reference=arr['tokens'].copy()
 assert reference.shape==(1024,1024)
 teacher=lens.load_backbone('FMLM-B-OWT','cuda').eval().requires_grad_(False);info={'length':int(teacher.config.model.length),'vocab':int(teacher.vocab_size)}
 assert info=={'length':1024,'vocab':50258};fold=cs.fold_gate(teacher,info,2,20261227,2)
 models={};sources={};generation_metrics={'one_mlp_a':{'agreement':[],'kl':[]}}
 for key,run,variant,count in [('one_mlp_a','native_attention_owt_no_exception_seed1','shared_mlp3',33107712)]:
  directory=ROOT/run/variant;path=directory/'checkpoint_step10000.pt';metadata=json.loads((directory/'metadata.json').read_text());state=torch.load(path,map_location='cpu',weights_only=False)
  checked_metadata(metadata,state['metadata'])
  assert state['step']==10000 and metadata['seed']==1 and metadata['teacher']=='FMLM-B-OWT' and metadata['fold_batch_size']==2 and metadata['donor']==3
  N.validate_metadata(metadata);model=N.NoExceptionOWT(teacher,2)
  params=R.unique_trainable(model)
  if params.keys()!=state['trainable'].keys():raise ValueError('Parameter names changed')
  with torch.no_grad():
   for name,p in params.items():p.copy_(state['trainable'][name])
  counts=cs.parameter_counts(model);assert counts=={'whole_model':110651986,'blocks':count,'trainable':count}
  models[key]=model.eval();sources[key]={'checkpoint':str(path.resolve()),'checkpoint_sha256':P.digest(path),'metadata':metadata,'parameters':counts}
 # Reproduce archived student/teacher first8 at the fidelity seed before new A.
 prefix=ROOT/'owt_no_exception_seed1_10000_shared_mlp3.npz'
 oldprefix=np.load(prefix);pg=torch.Generator(device='cuda').manual_seed(20261117)
 with torch.no_grad():
  for start in range(0,8,2):
   z=torch.randn(2,1024,50258,device='cuda',generator=pg)
   np.testing.assert_array_equal(lens.model_logprobs(teacher,z,0.,1.).argmax(-1).cpu().numpy(),oldprefix['teacher_tokens'][start:start+2])
   np.testing.assert_array_equal(model(z).argmax(-1).cpu().numpy(),oldprefix['student_tokens'][start:start+2])
 oldprefix.close()
 cached_paths={'allocation':ROOT/'owt_allocation_preservation_seed20261229/summary.json','neighbor':ROOT/'owt_neighbor_preservation_seed20261229/summary.json'}
 cached_summaries={name:json.loads(path.read_text()) for name,path in cached_paths.items()}
 for saved in cached_summaries.values():
  validate_primary(saved)
  for field in ('existing_generation','existing_features'):
   if P.digest(saved[field])!=saved[field+'_sha256']:raise ValueError('Cached comparator provenance changed')
 allocation,neighbor=cached_summaries['allocation'],cached_summaries['neighbor']
 if allocation['sets']['native_attention_a']!=neighbor['sets']['native_attention_a']:raise ValueError('Duplicate primary cache identity changed')
 cached_rows={'native_attention_a':allocation['sets']['native_attention_a'],'attention_only_a':allocation['sets']['attention_only_a'],'native_neighbor_a':neighbor['sets']['native_neighbor_a']}
 for key,row in cached_rows.items():
  for kind in ('tokens','features'):
   if P.digest(row[kind+'_path'])!=row[kind+'_sha256']:raise ValueError('Comparator archive changed')
  if P.digest(row['source']['checkpoint'])!=row['source']['checkpoint_sha256']:raise ValueError('Comparator checkpoint changed')
  m=row['source']['metadata'];assert m['teacher']=='FMLM-B-OWT' and m['seed']==1 and m['fold_batch_size']==2 and m['donor']==3
  assert row['feature_metadata']['set']==key and row['feature_metadata']['seed']==20261229 and row['feature_metadata']['protocol']==P.PROTOCOL
 generator=torch.Generator(device='cuda').manual_seed(20261229);tokens={'one_mlp_a':[]}
 with torch.no_grad():
  for start in range(0,1024,2):
   z=torch.randn(2,1024,50258,device='cuda',generator=generator);ref=lens.model_logprobs(teacher,z,0.,1.);yt=ref.argmax(-1)
   np.testing.assert_array_equal(yt.cpu().numpy(),reference[start:start+2])
   for key,model in models.items():
    got=model(z);ys=got.argmax(-1);tokens[key].append(ys.cpu().numpy())
    generation_metrics[key]['agreement'].extend((ys==yt).float().mean(-1).cpu().tolist());generation_metrics[key]['kl'].extend((ref.exp()*(ref-got)).sum(-1).mean(-1).cpu().tolist())
   if (start+2)%256==0:print('allocation generation',start+2,'/1024',flush=True)
 tokens={key:np.concatenate(values) for key,values in tokens.items()};generation_seconds=time.monotonic()-started
 a.out.mkdir();records=dict(cached_rows)
 for key in cached_rows:generation_metrics[key]=(neighbor if key=='native_neighbor_a' else allocation)['metrics'][key]
 for key,ids in tokens.items():
  P.clean_source_ids(ids);path=a.out/f'{key}_tokens.npz';np.savez_compressed(path,tokens=ids)
  records[key]={'tokens_path':str(path.resolve()),'tokens_sha256':P.digest(path),'source':sources[key]}
 del models,teacher,model,params,state,z,ref,got;torch.cuda.empty_cache()
 # Precision flags change only after all original-shape generation is complete.
 extractor=P.Extractor(batch_size=8);check,_,_=extractor.extract(reference[:16]);old=cached['feature_sets']['original_a']
 if P.digest(old['path'])!=old['sha256']:raise ValueError('Original feature cache changed')
 with np.load(old['path']) as arr:np.testing.assert_array_equal(check,arr['features'][:16])
 cached_feature_gates={}
 for key,row in cached_rows.items():
  with np.load(row['tokens_path']) as arr:cachedids=arr['tokens'][:16].copy()
  check_comparator,_,_=extractor.extract(cachedids)
  with np.load(row['features_path']) as arr:np.testing.assert_array_equal(check_comparator,arr['features'][:16])
  cached_feature_gates[key]=True
 for key,ids in tokens.items():
  values,stats,seconds=extractor.extract(ids);meta={'protocol':P.PROTOCOL,'set':key,'seed':20261229,'shape':[1024,1024],'batch_size':8,'tokens_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}
  path=a.out/f'{key}_features.npz';np.savez_compressed(path,features=values,lengths=np.asarray(stats['feature_lengths']),metadata=np.asarray(json.dumps(meta,sort_keys=True)),statistics=np.asarray(json.dumps(stats,sort_keys=True)))
  records[key].update(features_path=str(path.resolve()),features_sha256=P.digest(path),feature_metadata=meta,statistics=stats,forward_seconds=seconds)
  print('features',key,seconds,flush=True)
 result={'status':'complete','protocol':P.PROTOCOL,'sets':records,'metrics':generation_metrics,'generation_seed':20261229,'training_seed':1,'step':10000,'n':1024,'batch_size':2,
  'fold_gate':fold,'actual_original_a_tokens_exact':True,'old_evaluation_first8_student_teacher_exact':True,'comparator_first16_features_exact':cached_feature_gates,'cached_summaries':{name:{'path':str(path),'sha256':P.digest(path)} for name,path in cached_paths.items()},'original_a_first16_features_exact':True,'runtime':extractor.runtime,
  'existing_generation':str(generation.resolve()),'existing_generation_sha256':P.digest(generation),'existing_features':str(cachedpath.resolve()),'existing_features_sha256':P.digest(cachedpath),
  'generation_seconds':generation_seconds,'seconds':time.monotonic()-started,'source_sha256':P.digest(__file__),'slurm_job_id':os.environ['SLURM_JOB_ID']}
 P.write_json(a.out/'summary.json',result)
 print('allocation complete',result['seconds'],{key:float(np.mean(value['agreement'])) for key,value in generation_metrics.items()},flush=True)

def score(a):
 import importlib,importlib.metadata
 import faiss,mauve
 from threadpoolctl import threadpool_limits
 if a.out.exists():raise FileExistsError(a.out)
 addition=json.loads(a.addition.read_text());existing=Path(addition['existing_features']);old=json.loads(existing.read_text())
 if addition['status']!='complete' or addition['protocol']!=P.PROTOCOL or set(addition['sets'])!=set(CELLS):raise ValueError('Wrong allocation feature sets')
 if P.digest(existing)!=addition['existing_features_sha256'] or P.digest(addition['existing_generation'])!=addition['existing_generation_sha256']:raise ValueError('Original study changed')
 features={}
 for key in ('original_a','original_b','calibration_c',*CELLS):
  if key in CELLS:row=addition['sets'][key];path=row['features_path'];digest=row['features_sha256'];meta=row['feature_metadata']
  else:row=old['feature_sets'][key];path=row['path'];digest=row['sha256'];meta=row['metadata']
  if P.digest(path)!=digest:raise ValueError('Feature archive changed')
  with np.load(path) as saved:
   if json.loads(str(saved['metadata']))!=meta:raise ValueError('Feature metadata changed')
   values=saved['features'].copy();lengths=saved['lengths']
  n=256 if key=='calibration_c' else 1024
  assert values.shape==(n,1280) and values.dtype==np.float32 and np.isfinite(values).all() and lengths.shape==(n,) and np.all((lengths>0)&(lengths<=1024))
  features[key]=values
 priorpath=ROOT/'owt_preservation_scores_seed20261229/summary.json';prior=json.loads(priorpath.read_text());assert prior['features_summary_sha256']==P.digest(existing)
 mmd=metrics(features);np.testing.assert_allclose(mmd['scores']['original_a']['mmd2_u'],prior['mmd']['scores']['original_a']['mmd2_u'],rtol=0,atol=1e-14)
 settings=prior['mauve_settings'];versions={name:importlib.metadata.version(name) for name in prior['versions']}
 if versions!=prior['versions'] or P.digest(importlib.import_module('mauve.compute_mauve').__file__)!=prior['official_mauve_source_sha256']:raise ValueError('MAUVE implementation/dependencies changed')
 for key,value in settings.items():
  if inspect.signature(mauve.compute_mauve).parameters[key].default!=value:raise ValueError('MAUVE defaults changed')
 score_paths={'allocation':ROOT/'owt_allocation_preservation_scores_seed20261229/summary.json','neighbor':ROOT/'owt_neighbor_preservation_scores_seed20261229/summary.json'}
 cached_scores={name:json.loads(path.read_text()) for name,path in score_paths.items()}
 reused_mauve={}
 for name,scores in cached_scores.items():
  reference=addition['cached_summaries'][name]
  if P.digest(reference['path'])!=reference['sha256'] or scores['addition_sha256']!=reference['sha256']:raise ValueError('Cached addition hash changed')
  if scores['versions']!=versions or scores['mauve_settings']!=settings or scores['official_mauve_source_sha256']!=prior['official_mauve_source_sha256']:raise ValueError('Cached score protocol changed')
 for key,source in [('native_attention_a','allocation'),('attention_only_a','allocation'),('native_neighbor_a','neighbor')]:
  scores=cached_scores[source];np.testing.assert_allclose(mmd['scores'][key]['mmd2_u'],scores['mmd']['scores'][key]['mmd2_u'],rtol=0,atol=1e-14)
  reused_mauve[key]=scores['mauve'][key]
 delta=np.asarray(addition['metrics'][CELLS[0]]['agreement'])-np.asarray(addition['metrics'][CELLS[1]]['agreement']);ix=np.random.default_rng(20261229).integers(0,1024,(3000,1024))
 result={'status':'running','protocol':P.PROTOCOL,'training_seed':1,'step':10000,'real_reference_available':False,'primary_comparison':'Native4 minus one-MLP3, same fixed A and independent original B/C.',
  'mmd':mmd,'mauve':{'original_a':prior['mauve']['original_a'],**reused_mauve},'mauve_settings':settings,'mauve_primary_seed':25,'mauve_algorithm_seeds':[25,26,27],
  'generation_metrics':{key:{metric:float(np.mean(value)) for metric,value in row.items()} for key,row in addition['metrics'].items()},
  'native4_minus_one_mlp_fidelity':{'mean':float(delta.mean()),'sequence_bootstrap_ci95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()},
  'uncertainty':'MAUVE seeds measure algorithm variation, not confidence. MMD paired jackknife conditions on B/C and excludes training uncertainty. No CI on original-original null distance.',
  'cached_score_summaries_sha256':{str(path):P.digest(path) for path in score_paths.values()},'addition_sha256':P.digest(a.addition),'existing_scores_sha256':P.digest(priorpath),'versions':versions,'official_mauve_source_sha256':prior['official_mauve_source_sha256'],'source_sha256':P.digest(__file__)}
 a.out.mkdir();faiss.omp_set_num_threads(1);started=time.monotonic()
 with threadpool_limits(limits=1):
  for key in ('one_mlp_a',):
   result['mauve'][key]={}
   for seed in [25,26,27]:
    value=mauve.compute_mauve(p_features=features['original_b'],q_features=features[key],seed=seed,**settings)
    row={name:float(getattr(value,name)) for name in ['mauve','mauve_star','frontier_integral','frontier_integral_star']};row.update(num_buckets=int(value.num_buckets),p_hist=value.p_hist.tolist(),q_hist=value.q_hist.tolist(),divergence_curve=value.divergence_curve.tolist())
    result['mauve'][key][str(seed)]=row;P.write_json(a.out/'summary.json',result);print(key,seed,value.mauve,flush=True)
 result.update(status='complete',seconds=time.monotonic()-started);P.write_json(a.out/'summary.json',result)

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('generate');q.add_argument('--out',type=Path,required=True)
 q=sub.add_parser('score');q.add_argument('--addition',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
 a=p.parse_args();(generate if a.command=='generate' else score)(a)

if __name__=='__main__':main()
