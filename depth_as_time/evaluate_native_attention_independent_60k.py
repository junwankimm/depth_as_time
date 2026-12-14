"""CPU-only LM preservation against the common independent original seed20261223."""
import argparse,hashlib,inspect,json,time
from pathlib import Path
import numpy as np
from depth_as_time.evaluate_cached_mauve import digest,load_features
from depth_as_time.probe_original_baseline import validate_source
from depth_as_time.probe_generation_distribution import calibration_bandwidth,squared_distances
from depth_as_time.probe_real_reference import independent_mmd,conditional_contrast_se


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preservation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 import faiss,mauve
 from threadpoolctl import threadpool_limits
 r=Path('depth_as_time/results/continuation_20261103');bp=r/'original_independent_features_seed20261223/summary.json';b=json.loads(bp.read_text());raw=json.loads(a.preservation.read_text())
 assert b['status']=='complete' and b['feature_protocol']==raw['feature_protocol'] and b['reproduction_gate']['bitwise_equal']
 for path,h in b['input_hashes'].items():assert digest(path)==h,path
 generation=r/'gaussian_input_confirm_seed20261123';gs=json.loads((generation/'summary.json').read_text())
 with np.load(generation/'original_vocabulary_noise.npz') as d:btokens=d['tokens']
 assert validate_source(gs,btokens)==b['provenance'];assert b['provenance']['generation_seed']==20261223
 reference,record=load_features(Path(b['feature_cache']['path']),b['feature_cache']['metadata'],(1024,1280));assert record['file_sha256']==b['feature_cache']['file_sha256']
 cache={v['metadata']['tokens_sha256']:v for v in raw['feature_caches'].values()}
 def get(ids):
  v=cache[hashlib.sha256(ids.tobytes()).hexdigest()];x,_=load_features(Path(v['path']),v['metadata'],(len(ids),1280));return x
 cp=Path(raw['calibration']);cal=json.loads(cp.read_text());assert cal['args']['seed']==20261111
 with np.load(cp.with_name(cp.stem+'_'+next(iter(cal['models']))+'.npz')) as d:ctokens=d['teacher_tokens']
 recomputed_sigma=calibration_bandwidth(get(ctokens));sigma=raw['sigma2']
 # BLAS reduction order moved the independent calibration median by2FP64 ULPs.
 # Verify a narrow8ULP roundoff bound and use the immutable stored bandwidth exactly.
 assert abs(recomputed_sigma-sigma)<=8*np.spacing(sigma)
 sets={};atokens=None;targetprovenance={};files=[a.preservation,bp,cp,generation/'summary.json',generation/'original_vocabulary_noise.npz',Path(b['feature_cache']['path']),Path(__file__)]
 for path,models in raw['evaluations'].items():
  path=Path(path);assert digest(path)==raw['manifest_sha256'][str(path)];manifest=json.loads(path.read_text());assert manifest['args']['seed']==20261117 and manifest['args']['n']==1024
  for name,row in models.items():
   if name not in ('mlp_anchor6','mlp_anchor7','attention_only','anchor6','anchor7'):continue
   tp=path.with_name(path.stem+'_'+name+'.npz')
   with np.load(tp) as d:yt=d['teacher_tokens'];ys=d['student_tokens']
   if atokens is None:atokens=yt.copy();sets['original_a']=get(yt)
   else:np.testing.assert_array_equal(atokens,yt)
   label=path.stem+'/'+name;sets[label]=get(ys);targetprovenance[label]=row['source_model'];files.extend([path,tp])
 assert atokens is not None
 hashes=lambda ids:{hashlib.sha256(row.tobytes()).hexdigest() for row in ids}
 ah,bh,ch=map(hashes,[atokens,btokens,ctokens]);overlap={'A_B_whole_sequences':len(ah&bh),'A_C_whole_sequences':len(ah&ch),'B_C_whole_sequences':len(bh&ch)}
 assert not any(overlap.values()),overlap
 kernel=lambda x,y:np.exp(-squared_distances(x,y)/(2*sigma));rr=kernel(reference,reference);within={};cross={};scores={}
 for k,x in sets.items():
  within[k]=kernel(x,x);cross[k]=kernel(x,reference).mean(1);scores[k]={'mmd2_u':independent_mmd(within[k],rr,kernel(x,reference))}
 candidate='native_attention_seed1_60000_n1024/mlp_anchor6';assert candidate in sets;contrasts={k:{'mmd2_difference':scores[candidate]['mmd2_u']-scores[k]['mmd2_u'],'reference_conditional_paired_jackknife_se':conditional_contrast_se(within[candidate],within[k],cross[candidate],cross[k])} for k in sets if k!='original_a' and k!=candidate}
 settings=json.loads((r/'mauve_original_independent_seed20261223/summary.json').read_text())['settings']
 for k,v in settings.items():assert inspect.signature(mauve.compute_mauve).parameters[k].default==v
 result={'status':'running','budget_scope':'Primarynative6@60k versus own30k and otherarchitectures@30k: qualitysensitivity, notmatchedtrainingbudget acrossallrows.','protocol':'All candidate A distributions vs SAME INDEPENDENT original B; standard independent U-MMD omits within diagonals and includes ALLcross terms. Independent C bandwidth. No CI on originalA-vsB null. Paired contrast conditions on B/C; no trainingseed or totalreference uncertainty. MAUVE25primary26/27algorithmvariation, notCI.','feature_protocol':raw['feature_protocol'],'n':1024,'seeds':{'A':20261117,'B':20261223,'C':20261111},'bandwidth_sigma2':sigma,'bandwidth_recomputed_delta':recomputed_sigma-sigma,'bandwidth_roundoff_gate_ulps':8,'whole_sequence_overlap':overlap,'canonical_feature_reproduction_gate':b['reproduction_gate'],'independent_original_provenance':b['provenance'],'targets':targetprovenance,'mmd':scores,'native_attention_minus_comparator':contrasts,'mauve_settings':settings,'mauve':{},'source_sha256':{str(x):digest(x) for x in files}}
 a.out.mkdir(parents=True);faiss.omp_set_num_threads(1);start=time.monotonic()
 with threadpool_limits(limits=1):
  for name,x in sets.items():
   result['mauve'][name]={}
   for seed in [25,26,27]:
    v=mauve.compute_mauve(p_features=reference,q_features=x,seed=seed,**settings);result['mauve'][name][str(seed)]={'mauve':float(v.mauve),'num_buckets':int(v.num_buckets),'p_hist':v.p_hist.tolist(),'q_hist':v.q_hist.tolist()};print(name,seed,v.mauve,flush=True)
 result.update(status='complete',seconds=time.monotonic()-start);(a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
