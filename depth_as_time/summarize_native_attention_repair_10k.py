"""Fixedpaired10k equal-capacity pair; fixed common independentB/C and real references."""
import hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_native_attention import paired_difference
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.probe_generation_distribution import squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se

def main():
 r=Path('depth_as_time/results/continuation_20261103');out=r/'native_attention_repair_summary_10000.json'
 if out.exists():raise FileExistsError(out)
 ep=r/'native_attention_repair_10000_n1024.json';d=json.loads(ep.read_text());q=json.loads((r/'native_attention_repair_10000_n1024_clean_audit.json').read_text());raw=json.loads((r/'native_attention_repair_10000_features/summary.json').read_text());real=json.loads((r/'native_attention_repair_10000_real_reference/summary.json').read_text());ind=json.loads((r/'native_attention_repair_10000_independent/summary.json').read_text());mauve=json.loads((r/'mauve_native_attention_repair_10000/summary.json').read_text());noise=json.loads((r/'native_attention_repair_training_noise_gate10000.json').read_text())
 assert d['actual_teacher_tokens_exact'] and noise['exact_pair_and_native6_training_noise_state'] and ind['status']==mauve['status']=='complete'
 cache={v['metadata']['tokens_sha256']:v for v in raw['feature_caches'].values()}
 def features(ids):
  record=cache[hashlib.sha256(ids.tobytes()).hexdigest()]
  with np.load(record['path']) as a:assert json.loads(str(a['metadata']))==record['metadata'];return a['features']
 with np.load(r/'native_attention_repair_10000_real_reference/reference_features.npz') as a:real_features=a['features']
 kernel=lambda a,b:np.exp(-squared_distances(a,b)/(2*raw['sigma2']))
 rows={};within={};cross={};expected=None
 for name,row in d['models'].items():
  with np.load(ep.with_name(ep.stem+'_'+name+'.npz')) as a:
   if expected is None:expected=a['teacher_tokens'].copy()
   else:np.testing.assert_array_equal(expected,a['teacher_tokens'])
   x=features(a['student_tokens'])
  within[name]=kernel(x,x);cross[name]=kernel(x,real_features).mean(1);label=ep.stem+'/'+name;qual=q['models'][name]
  rows[name]={k:row[k] for k in ['agreement','kl','entropy','parameters']};rows[name].update(clean_ppl=qual['strict']['ppl'],repeated_bigram_fraction=qual['mean_repeated_bigram_fraction'],corpus_distinct2=qual['corpus_distinct2'],independent_original_mmd=ind['mmd'][label]['mmd2_u'],independent_original_mauve={s:v['mauve'] for s,v in ind['mauve'][label].items()},real_mmd=real['evaluations'][str(ep)][name]['mmd2_u_to_real'],real_mauve={s:v['mauve'] for s,v in mauve['scores'][label].items()})
 contrasts={};candidate='mlp6_extra11'
 for name in ('mlp6_extra0','mlp_anchor6'):
  contrasts[name]={'fidelity':paired_difference(d['models'][candidate]['per_sequence_agreement'],d['models'][name]['per_sequence_agreement']),'kl':paired_difference(d['models'][candidate]['per_sequence_kl'],d['models'][name]['per_sequence_kl']),'clean_ppl_ratio':paired_ppl_ratio(q['models'][candidate]['strict'],q['models'][name]['strict']),'independent_original_mmd':ind['extra11_minus_comparator'][ep.stem+'/'+name],'real_mmd_difference':rows[candidate]['real_mmd']-rows[name]['real_mmd'],'real_reference_conditional_paired_jackknife_se':conditional_contrast_se(within[candidate],within[name],cross[candidate],cross[name])}
 result={'step':10000,'seed':1,'n':1024,'rows':rows,'extra11_minus_comparator':contrasts,'original':{'clean_ppl':q['models']['teacher']['strict']['ppl'],'entropy':d['teacher']['entropy'],'independent_mmd':ind['mmd']['original_a']['mmd2_u'],'independent_mauve':{s:v['mauve'] for s,v in ind['mauve']['original_a'].items()},'real_mmd':real['original']['mmd2_u_to_real'],'real_mauve':{s:v['mauve'] for s,v in mauve['scores']['original'].items()}},'gates':{'exact_teacher_tokens':True,'exact_pair_and_native6_training_noise_state':True,'pair_equal_params':rows['mlp6_extra11']['parameters']==rows['mlp6_extra0']['parameters']},'limits':'Fixedpaired10kseed1 pair selected for quality repair after60k plateau. Equal3MLPcapacity controls only parameter count, not teacher-derived initial function, source identity/location, head coadaptation or hinted objective. Own0 was marginal frozenKLwinner beforeaddingown6, notconditionalimportanceoracle. Smaller native6 comparison changescapacity. Bootstrap conditionaloncheckpoint, MMDSE conditionalonfixedB/C orrealreference; MAUVEseeds25/26/27 algorithmvariation notCI. No architecture novelty/causalphase/languageselectivity claim. Noautomatic30k.'}
 out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
