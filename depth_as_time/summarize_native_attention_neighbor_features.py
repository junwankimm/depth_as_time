"""Fixed-protocol paired feature contrasts for the native-attention complement."""
import hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.probe_generation_distribution import paired_kernel,summarize_kernel,squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se
from depth_as_time.summarize_native_attention import paired_difference
r=Path('depth_as_time/results/continuation_20261103');p=r/'native_attention_neighbor_features/summary.json';raw=json.loads(p.read_text());real_summary=json.loads((r/'native_attention_neighbor_real_reference/summary.json').read_text());sigma=raw['sigma2'];cache={v['metadata']['tokens_sha256']:v for v in raw['feature_caches'].values()}
def features(ids):
 record=cache[hashlib.sha256(ids.tobytes()).hexdigest()]
 with np.load(record['path']) as d:assert json.loads(str(d['metadata']))==record['metadata'];return d['features']
def load(stem,name):
 d=json.loads((r/(stem+'.json')).read_text())['models'][name]
 with np.load(r/(stem+'_'+name+'.npz')) as a:teacher=a['teacher_tokens'];student=a['student_tokens']
 return d,teacher,features(student)
c,ids,x=load('native_attention_seed1_10000_n1024','mlp_anchor6');y=features(ids)
with np.load(r/'native_attention_neighbor_real_reference/reference_features.npz') as d:real=d['features']
def kernel(a,b):return np.exp(-squared_distances(a,b)/(2*sigma))
xx=kernel(x,x);xr=kernel(x,real).mean(1);h=paired_kernel(y,x,sigma);comparisons={}
for stem,name in [('quality_seed1_10000','anchor6'),('attention_capacity_seed1_10000','attention_only'),('native_attention_neighbor_seed1_10000_n1024','mlp_anchor7')]:
 b,bids,z=load(stem,name);np.testing.assert_array_equal(ids,bids)
 xxname=f'{r}/{stem}.json';cpath=str(r/'native_attention_seed1_10000_n1024.json')
 realdiff=real_summary['evaluations'][cpath]['mlp_anchor6']['mmd2_u_to_real']-real_summary['evaluations'][xxname][name]['mmd2_u_to_real']
 comparisons[name]={'fidelity':paired_difference(c['per_sequence_agreement'],b['per_sequence_agreement']),'kl':paired_difference(c['per_sequence_kl'],b['per_sequence_kl']),'preservation_mmd_difference':summarize_kernel(h-paired_kernel(y,z,sigma),1000),'real_mmd_difference':realdiff,'real_mmd_reference_conditional_paired_jackknife_se':conditional_contrast_se(xx,kernel(z,z),xr,kernel(z,real).mean(1))}
result={'n':1024,'seed':20261117,'step':10000,'native_attention_minus_comparator':comparisons,'original_real_mmd':real_summary['original'],'limits':'Preservation uses paired original/compressed noise and excludes all paired diagonals. Descriptive paired bootstrap only. Real comparison uses independent heldout2048 and common independent bandwidth calibration; jackknife conditions on realreference. MAUVE protocol in separate immutable summary. No near-null equivalence claim.'}
out=r/'native_attention_neighbor_feature_contrasts.json'
if out.exists():raise FileExistsError(out)
out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
