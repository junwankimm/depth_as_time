"""Report complementary sharing at matched training steps and exact evaluation noise."""
import argparse,json
from pathlib import Path
import numpy as np


def paired_difference(a,b):
 a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
 if a.ndim!=1 or a.shape!=b.shape or not np.isfinite(a-b).all():raise ValueError('Paired finite sequences required')
 d=a-b;indices=np.random.default_rng(20261231).integers(0,len(d),(5000,len(d)))
 return {'difference':float(d.mean()),'paired_sequence_bootstrap_ci95':np.quantile(d[indices].mean(1),[.025,.975]).tolist()}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--step',type=int,choices=[3000,10000],required=True);a=p.parse_args()
 r=Path('depth_as_time/results/continuation_20261103');d=json.loads((r/f'native_attention_matched_{a.step}.json').read_text());q=json.loads((r/f'native_attention_matched_{a.step}_clean_audit.json').read_text());g=json.loads((r/f'native_attention_training_noise_gate{a.step}.json').read_text())
 assert d['actual_teacher_tokens_exact'] and g['exact_training_noise_state_all_three']
 rows={}
 for name,m in d['models'].items():
  quality=q['models'][name];rows[name]={k:m[k] for k in ('agreement','kl','entropy','parameters')}
  rows[name].update(clean_ppl=quality['strict']['ppl'],clean_ppl_sequence_ci95=quality['strict']['sequence_bootstrap_ci95'],repeated_bigram_fraction=quality['mean_repeated_bigram_fraction'],corpus_distinct2=quality['corpus_distinct2'],source_special_fraction=quality['source_special_fraction'])
 from depth_as_time.audit_generation_quality import paired_ppl_ratio
 contrasts={name:{'agreement':paired_difference(d['models']['mlp_anchor6']['per_sequence_agreement'],m['per_sequence_agreement']),'kl':paired_difference(d['models']['mlp_anchor6']['per_sequence_kl'],m['per_sequence_kl']),'clean_ppl_ratio':paired_ppl_ratio(q['models']['mlp_anchor6']['strict'],q['models'][name]['strict'])} for name,m in d['models'].items() if name!='mlp_anchor6'}
 result={'step':a.step,'training_seed':1,'evaluation_seed':20261117,'n':256,'rows':rows,'native_attention_minus_comparator':contrasts,'original_clean_ppl':q['models']['teacher']['strict']['ppl'],'exact_teacher_tokens':True,'exact_training_noise_state':True,
 'limits':'Single seed. Capacities differ: 12 native attention sets plus2MLPs versus1attention plus2MLPs or1attention plus12MLPs. Parameter reduction only, not measured speedup. Clean generation PPL is a scorer diagnostic, not real-data distribution equivalence. No attribution to attention cross-token mediation or language exclusivity.'}
 out=r/f'native_attention_summary_{a.step}.json'
 if out.exists():raise FileExistsError(out)
 out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
