"""Fixed60k quality sensitivity: own30k and existingattention-only30k are distinct budgets."""
import hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_native_attention import paired_difference
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.probe_generation_distribution import paired_kernel,summarize_kernel,squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se
r=Path('depth_as_time/results/continuation_20261103');out=r/'native_attention_summary_60000.json'
if out.exists():raise FileExistsError(out)
p=r/'native_attention_seed1_60000_n1024.json';d=json.loads(p.read_text());q=json.loads((r/'native_attention_seed1_60000_n1024_clean_audit.json').read_text());old=json.loads((r/'native_attention_matched_30000_n1024.json').read_text());oq=json.loads((r/'native_attention_matched_30000_n1024_clean_audit.json').read_text());raw=json.loads((r/'native_attention_60000_features/summary.json').read_text());realraw=json.loads((r/'native_attention_60000_real_reference/summary.json').read_text());ind=json.loads((r/'native_attention_independent_60000/summary.json').read_text());mauve=json.loads((r/'mauve_native_attention_60000/summary.json').read_text())
np.testing.assert_array_equal(q['models']['teacher']['strict']['per_sequence_count'],oq['models']['teacher']['strict']['per_sequence_count']);np.testing.assert_allclose(q['models']['teacher']['strict']['per_sequence_nll'],oq['models']['teacher']['strict']['per_sequence_nll'],rtol=2e-5,atol=1e-6)
with np.load(p.with_name(p.stem+'_mlp_anchor6.npz')) as a:yt=a['teacher_tokens'];ys=a['student_tokens']
cache={v['metadata']['tokens_sha256']:v for v in raw['feature_caches'].values()}
def features(ids):
 record=cache[hashlib.sha256(ids.tobytes()).hexdigest()]
 with np.load(record['path']) as a:assert json.loads(str(a['metadata']))==record['metadata'];return a['features']
sigma=raw['sigma2'];x,y=features(ys),features(yt);h=paired_kernel(y,x,sigma);kernel=lambda a,b:np.exp(-squared_distances(a,b)/(2*sigma))
with np.load(r/'native_attention_60000_real_reference/reference_features.npz') as a:real=a['features']
xx=kernel(x,x);xr=kernel(x,real).mean(1);new=d['models']['mlp_anchor6'];candidate=p.stem+'/mlp_anchor6';contrasts={}
for name,stem,var in [('native6_30000','native_attention_seed1_30000_n1024','mlp_anchor6'),('attention_only_30000','attention_capacity_seed1_30000','attention_only')]:
 bp=r/(stem+'.json');b=json.loads(bp.read_text())['models'][var]
 with np.load(bp.with_name(bp.stem+'_'+var+'.npz')) as a:np.testing.assert_array_equal(a['teacher_tokens'],yt);z=features(a['student_tokens'])
 quality=oq['models']['mlp_anchor6' if name.startswith('native6') else 'attention_only']['strict'];label=stem+'/'+var
 point=realraw['evaluations'][str(p)]['mlp_anchor6']['mmd2_u_to_real']-realraw['evaluations'][str(bp)][var]['mmd2_u_to_real']
 contrasts[name]={'fidelity':paired_difference(new['per_sequence_agreement'],b['per_sequence_agreement']),'kl':paired_difference(new['per_sequence_kl'],b['per_sequence_kl']),'clean_ppl_ratio':paired_ppl_ratio(q['models']['mlp_anchor6']['strict'],quality),'independent_original_mmd':ind['native_attention_minus_comparator'][label],'historical_paired_mmd_difference':summarize_kernel(h-paired_kernel(y,z,sigma),1000),'real_mmd_difference':point,'real_reference_conditional_paired_jackknife_se':conditional_contrast_se(xx,kernel(z,z),xr,kernel(z,real).mean(1))}
v=q['models']['mlp_anchor6']['strict'];row={k:new[k] for k in ['agreement','kl','entropy','parameters']};row.update(clean_ppl=v['ppl'],original_clean_ppl=q['models']['teacher']['strict']['ppl'],independent_original_mmd=ind['mmd'][candidate]['mmd2_u'],independent_original_mauve={s:x['mauve'] for s,x in ind['mauve'][candidate].items()},real_mmd=realraw['evaluations'][str(p)]['mlp_anchor6']['mmd2_u_to_real'],real_mauve={s:x['mauve'] for s,x in mauve['scores'][candidate].items()},historical_same_noise_mauve={s:x['mauve'] for s,x in mauve['generator_preservation_scores'][candidate].items()},prefix256={'agreement':float(np.mean(new['per_sequence_agreement'][:256])),'kl':float(np.mean(new['per_sequence_kl'][:256])),'clean_ppl':float(np.exp(sum(v['per_sequence_nll'][:256])/sum(v['per_sequence_count'][:256])))})
result={'protocol':'Fixed60kendpoint, n1024canonicalA; own30k versus60k withinarchitecture andattention_only30k areexplicitlydifferenttrainingbudgets. One trainingseed. No intermediatequalityselection. CommonindependentB-as-P andfixedC; realreferenceunchanged. HistoricalpairedMAUVEseparate. BootstrapCIsconditionaloncheckpoints/noise; MMDjackknifeconditionalonreference.','native6_60000':row,'contrasts':contrasts,'teacher_tokens_and_scoring_protocol_gates':True,'source_sha256':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [p,r/'native_attention_independent_60000/summary.json',r/'mauve_native_attention_60000/summary.json',Path(__file__)]}}
out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
