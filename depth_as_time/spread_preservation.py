"""Add the saved OWT spread model to the immutable independent-reference study."""
import argparse,hashlib,inspect,json,os,time
from pathlib import Path
import numpy as np
from depth_as_time import owt_preservation as P

ROOT=Path('depth_as_time/results/continuation_20261103')
CANDIDATES=(*P.CANDIDATES,'spread_a')

def mmd_scores(features):
 sigma=P.calibration_bandwidth(features['calibration_c']);kernel=lambda a,b:np.exp(-P.squared_distances(a,b)/(2*sigma))
 reference=features['original_b'];rr=kernel(reference,reference);within={};cross={};rows={}
 for key in CANDIDATES:
  within[key]=kernel(features[key],features[key]);cross[key]=kernel(features[key],reference)
  rows[key]={'n':len(features[key]),'mmd2_u':P.independent_mmd(within[key],rr,cross[key])}
 return {'sigma2':sigma,'scores':rows,'phase_minus_spread':{
  'mmd2_difference':rows['phase_a']['mmd2_u']-rows['spread_a']['mmd2_u'],
  'reference_conditional_paired_jackknife_se':P.conditional_contrast_se(within['phase_a'],within['spread_a'],cross['phase_a'].mean(1),cross['spread_a'].mean(1)),
  'meaning':'Negative favors contiguous phase. Conditional on the same independent B and bandwidth C; excludes reference and training uncertainty.'},
  'protocol':'Independent U-MMD: omit within-set diagonals; include every cross term. No confidence interval on original-original null distance.'}


def generate_features(a):
 import torch
 from depth_as_time import component_share as cs,lens,spread_share as S,refine_component_ema as R
 from depth_as_time.eval_component_share import checked_metadata
 if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():raise RuntimeError('Slurm CUDA required')
 if a.out.exists():raise FileExistsError(a.out)
 started=time.monotonic();generation=ROOT/'owt_preservation_generation_seed20261229/manifest.json';features=ROOT/'owt_preservation_features_seed20261229/summary.json'
 original=json.loads(generation.read_text());cached=json.loads(features.read_text());P.validate_sets(original)
 if cached['protocol']!=P.PROTOCOL or cached['generation_sha256']!=P.digest(generation):raise ValueError('Original feature provenance changed')
 refrow=original['sets']['original_a'];refpath=Path(refrow['path'])
 if P.digest(refpath)!=refrow['sha256']:raise ValueError('Original A token archive changed')
 with np.load(refpath) as data:reference=data['tokens'].copy()
 if reference.shape!=(1024,1024):raise ValueError('Expected immutable original A1024')
 teacher=lens.load_backbone('FMLM-B-OWT','cuda').eval().requires_grad_(False)
 info={'length':int(teacher.config.model.length),'vocab':int(teacher.vocab_size)}
 if info!={'length':1024,'vocab':50258}:raise ValueError('Wrong OWT dimensions')
 fold=cs.fold_gate(teacher,info,2,20261227,2)
 directory=ROOT/'spread_owt_seed0/spread4';path=directory/'checkpoint_step10000.pt'
 metadata=json.loads((directory/'metadata.json').read_text());state=torch.load(path,map_location='cpu',weights_only=False)
 S.validate_metadata(metadata);checked_metadata(metadata,state['metadata'])
 if state['step']!=10000 or metadata['seed']!=0 or metadata['fold_batch_size']!=2:raise ValueError('Expected immutable seed-zero OWT10k/B2 spread')
 model=S.SpreadShared(teacher,2);params=R.unique_trainable(model)
 if params.keys()!=state['trainable'].keys():raise ValueError('Spread parameter names changed')
 with torch.no_grad():
  for name,p in params.items():p.copy_(state['trainable'][name])
 if cs.parameter_counts(model)['trainable']!=11877888:raise ValueError('Spread capacity changed')
 generator=torch.Generator(device='cuda').manual_seed(20261229);tokens=[];agreement=[];kl=[]
 with torch.no_grad():
  for start in range(0,1024,2):
   z=torch.randn(2,1024,50258,device='cuda',generator=generator);ref=lens.model_logprobs(teacher,z,0.,1.);got=model(z)
   yt=ref.argmax(-1);ys=got.argmax(-1);np.testing.assert_array_equal(yt.cpu().numpy(),reference[start:start+2])
   tokens.append(ys.cpu().numpy());agreement.extend((ys==yt).float().mean(-1).cpu().tolist());kl.extend((ref.exp()*(ref-got)).sum(-1).mean(-1).cpu().tolist())
   if (start+2)%256==0:print('spread generation',start+2,'/1024',flush=True)
 ids=np.concatenate(tokens);P.clean_source_ids(ids);generation_seconds=time.monotonic()-started
 a.out.mkdir();tokenpath=a.out/'spread_a_tokens.npz';np.savez_compressed(tokenpath,tokens=ids)
 # Constructor changes global precision flags, so generation is fully complete first.
 del model,teacher,state,params,z,ref,got;torch.cuda.empty_cache()
 extractor=P.Extractor(batch_size=8)
 check,_,_=extractor.extract(reference[:16]);oldrecord=cached['feature_sets']['original_a']
 if P.digest(oldrecord['path'])!=oldrecord['sha256']:raise ValueError('Original A feature cache changed')
 with np.load(oldrecord['path']) as data:np.testing.assert_array_equal(check,data['features'][:16])
 values,statistics,seconds=extractor.extract(ids)
 featuremeta={'protocol':P.PROTOCOL,'set':'spread_a','seed':20261229,'shape':[1024,1024],'batch_size':8,'tokens_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}
 destination=a.out/'spread_a_features.npz';np.savez_compressed(destination,features=values,lengths=np.asarray(statistics['feature_lengths']),metadata=np.asarray(json.dumps(featuremeta,sort_keys=True)),statistics=np.asarray(json.dumps(statistics,sort_keys=True)))
 result={'status':'complete','protocol':P.PROTOCOL,'set':'spread_a','n':1024,'seed':20261229,'generation_batch_size':2,
  'tokens':{'path':str(tokenpath.resolve()),'sha256':P.digest(tokenpath)},'features':{'path':str(destination.resolve()),'sha256':P.digest(destination),'metadata':featuremeta},
  'metrics':{'agreement':agreement,'kl':kl},'statistics':statistics,'runtime':extractor.runtime,'fold_gate':fold,
  'actual_original_a_tokens_exact':True,'original_a_first16_features_exact':True,
  'checkpoint':str(path.resolve()),'checkpoint_sha256':P.digest(path),'source_metadata':metadata,
  'existing_generation':str(generation.resolve()),'existing_generation_sha256':P.digest(generation),
  'existing_features':str(features.resolve()),'existing_features_sha256':P.digest(features),
  'generation_seconds':generation_seconds,'feature_forward_seconds':seconds,'seconds':time.monotonic()-started,
  'source_sha256':P.digest(__file__),'slurm_job_id':os.environ['SLURM_JOB_ID']}
 P.write_json(a.out/'summary.json',result);print('spread complete',np.mean(agreement),np.mean(kl),'seconds',result['seconds'],flush=True)


def score(a):
 import importlib,importlib.metadata
 import faiss,mauve
 from threadpoolctl import threadpool_limits
 if a.out.exists():raise FileExistsError(a.out)
 addition=json.loads(a.addition.read_text());existing=Path(addition['existing_features']);generation=Path(addition['existing_generation'])
 if addition['status']!='complete' or addition['protocol']!=P.PROTOCOL or addition['set']!='spread_a' or addition['n']!=1024 or addition['seed']!=20261229:raise ValueError('Wrong spread protocol')
 if P.digest(existing)!=addition['existing_features_sha256'] or P.digest(generation)!=addition['existing_generation_sha256']:raise ValueError('Immutable original study changed')
 old=json.loads(existing.read_text());features={}
 for key in (*P.SETS,'spread_a'):
  row=addition['features'] if key=='spread_a' else old['feature_sets'][key]
  if P.digest(row['path'])!=row['sha256']:raise ValueError('Feature archive changed')
  with np.load(row['path']) as data:
   if json.loads(str(data['metadata']))!=row['metadata']:raise ValueError('Feature metadata changed')
   values=data['features'].copy();lengths=data['lengths']
  n=256 if key=='calibration_c' else 1024
  if values.shape!=(n,1280) or values.dtype!=np.float32 or not np.isfinite(values).all() or lengths.shape!=(n,) or np.any(lengths<1) or np.any(lengths>1024):raise ValueError('Invalid feature shape/dtype/lengths')
  features[key]=values
 priorpath=ROOT/'owt_preservation_scores_seed20261229/summary.json';prior=json.loads(priorpath.read_text())
 if prior['features_summary_sha256']!=P.digest(existing):raise ValueError('Existing score provenance differs')
 mmd=mmd_scores(features)
 for key in P.CANDIDATES:np.testing.assert_allclose(mmd['scores'][key]['mmd2_u'],prior['mmd']['scores'][key]['mmd2_u'],rtol=0,atol=1e-14)
 settings=prior['mauve_settings']
 for key,value in settings.items():
  if inspect.signature(mauve.compute_mauve).parameters[key].default!=value:raise ValueError('MAUVE defaults changed')
 if prior['official_mauve_source_sha256']!=P.digest(importlib.import_module('mauve.compute_mauve').__file__):raise ValueError('MAUVE implementation changed')
 versions={name:importlib.metadata.version(name) for name in ['mauve-text','faiss-cpu','numpy','scipy','scikit-learn']}
 if versions!=prior['versions']:raise ValueError('MAUVE numerical dependency versions changed')
 gen=json.loads(generation.read_text());difference=np.asarray(gen['metrics']['phase_a']['agreement'])-np.asarray(addition['metrics']['agreement'])
 ix=np.random.default_rng(20261229).integers(0,1024,(3000,1024))
 result={'status':'running','protocol':P.PROTOCOL,'candidates':list(CANDIDATES),'real_reference_available':False,
  'primary_comparison':'Contiguous phase minus spread, common A noise and independent original B; C bandwidth remains fixed.',
  'mmd':mmd,'mauve':dict(prior['mauve']),'mauve_settings':settings,'mauve_primary_seed':25,'mauve_algorithm_seeds':[25,26,27],
  'phase_minus_spread_fidelity':{'mean':float(difference.mean()),'sequence_bootstrap_ci95':np.quantile(difference[ix].mean(1),[.025,.975]).tolist()},
  'spread_metrics':{key:float(np.mean(value)) for key,value in addition['metrics'].items()},
  'uncertainty':'MAUVE seeds are algorithm variation, not confidence intervals. MMD paired jackknife is conditional on B/C and excludes training variation. No CI on original-original null distance.',
  'existing_scores':str(priorpath),'existing_scores_sha256':P.digest(priorpath),'addition_sha256':P.digest(a.addition),
  'source_sha256':P.digest(__file__),'official_mauve_source_sha256':prior['official_mauve_source_sha256'],
  'versions':versions}
 a.out.mkdir();faiss.omp_set_num_threads(1);started=time.monotonic();result['mauve']['spread_a']={}
 with threadpool_limits(limits=1):
  for seed in [25,26,27]:
   tick=time.monotonic();value=mauve.compute_mauve(p_features=features['original_b'],q_features=features['spread_a'],seed=seed,**settings)
   row={name:float(getattr(value,name)) for name in ['mauve','mauve_star','frontier_integral','frontier_integral_star']}
   row.update(num_buckets=int(value.num_buckets),seconds=time.monotonic()-tick,p_hist=value.p_hist.tolist(),q_hist=value.q_hist.tolist(),divergence_curve=value.divergence_curve.tolist())
   result['mauve']['spread_a'][str(seed)]=row;P.write_json(a.out/'summary.json',result);print('spread',seed,'MAUVE',value.mauve,flush=True)
 result.update(status='complete',seconds=time.monotonic()-started);P.write_json(a.out/'summary.json',result)


def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('generate-features');q.add_argument('--out',type=Path,required=True)
 q=sub.add_parser('score');q.add_argument('--addition',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
 a=p.parse_args();(generate_features if a.command=='generate-features' else score)(a)

if __name__=='__main__':main()
