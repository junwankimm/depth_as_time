"""Fixed100k quality trajectory on historical andfreshA; budgets explicitly differ."""
import hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_native_attention import paired_difference
from depth_as_time.audit_generation_quality import paired_ppl_ratio
from depth_as_time.probe_generation_distribution import squared_distances
from depth_as_time.probe_real_reference import conditional_contrast_se
R=Path('depth_as_time/results/continuation_20261103');D=R/'native_attention_100k_fresh_seed20270111';OLD=R/'fresh_allocation_confirm_seed20270111'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def axis(rawpath,realpath,indpath,mauvepath,specs):
 raw,real,ind,mauve=map(read,[rawpath,realpath,indpath,mauvepath]);assert ind['status']==mauve['status']=='complete'
 cache={v['metadata']['tokens_sha256']:v for v in raw['feature_caches'].values()}
 def features(ids):
  record=cache[hashlib.sha256(ids.tobytes()).hexdigest()]
  with np.load(record['path']) as a:assert json.loads(str(a['metadata']))==record['metadata'];return a['features']
 with np.load(Path(realpath).parent/'reference_features.npz') as a:reference=a['features']
 kernel=lambda a,b:np.exp(-squared_distances(a,b)/(2*raw['sigma2']))
 rows={};evaluations={};quality={};within={};cross={};teacher=None;teacherq=None;sources={};labels={}
 for tag,ep,qp,step in specs:
  d,q=read(ep),read(qp);m=d['models']['mlp_anchor6'];v=q['models']['mlp_anchor6'];assert m['step']==step and m['training_seed']==1
  assert m['parameters']=={'whole_model':85040186,'blocks':37830144,'trainable':37830144}
  tp=ep.with_name(ep.stem+'_mlp_anchor6.npz')
  with np.load(tp) as a:
   if teacher is None:teacher=a['teacher_tokens'].copy();teacherq=q['models']['teacher']['strict']
   else:np.testing.assert_array_equal(teacher,a['teacher_tokens'])
   np.testing.assert_array_equal((a['teacher_tokens']==a['student_tokens']).mean(1),m['per_sequence_agreement']);x=features(a['student_tokens'])
  np.testing.assert_array_equal(teacherq['per_sequence_count'],q['models']['teacher']['strict']['per_sequence_count'])
  np.testing.assert_allclose(teacherq['per_sequence_nll'],q['models']['teacher']['strict']['per_sequence_nll'],rtol=2e-5,atol=1e-6)
  label=ep.stem+'/mlp_anchor6';labels[tag]=label;evaluations[tag]=m;quality[tag]=v['strict'];within[tag]=kernel(x,x);cross[tag]=kernel(x,reference).mean(1)
  rows[tag]={k:m[k] for k in ['step','agreement','kl','entropy','parameters']};rows[tag].update(clean_ppl=v['strict']['ppl'],repeat2=v['mean_repeated_bigram_fraction'],distinct2=v['corpus_distinct2'],independent_original_mmd=ind['mmd'][label]['mmd2_u'],independent_original_mauve={s:z['mauve'] for s,z in ind['mauve'][label].items()},real_mmd=real['evaluations'][str(ep)]['mlp_anchor6']['mmd2_u_to_real'],real_mauve={s:z['mauve'] for s,z in mauve['scores'][label].items()})
  for p in (ep,qp,tp):sources[str(p)]=sha(p)
 candidate='native6_100000';assert candidate in rows;contrasts={}
 for tag in rows:
  if tag==candidate:continue
  contrasts[tag]={'fidelity':paired_difference(evaluations[candidate]['per_sequence_agreement'],evaluations[tag]['per_sequence_agreement']),'kl':paired_difference(evaluations[candidate]['per_sequence_kl'],evaluations[tag]['per_sequence_kl']),'clean_ppl_ratio':paired_ppl_ratio(quality[candidate],quality[tag]),'independent_original_mmd':ind['native_attention_minus_comparator'][labels[tag]],'real_mmd_difference':rows[candidate]['real_mmd']-rows[tag]['real_mmd'],'real_reference_conditional_paired_jackknife_se':conditional_contrast_se(within[candidate],within[tag],cross[candidate],cross[tag])}
 for p in [rawpath,realpath,indpath,mauvepath]:sources[str(p)]=sha(p)
 return {'rows':rows,'100k_minus_comparator':contrasts,'original':{'clean_ppl':teacherq['ppl'],'independent_mmd':ind['mmd']['original_a']['mmd2_u'],'independent_mauve':{s:v['mauve'] for s,v in ind['mauve']['original_a'].items()},'real_mmd':real['original']['mmd2_u_to_real'],'real_mauve':{s:v['mauve'] for s,v in mauve['scores']['original'].items()}},'exact_teacher_and_scoring_protocol_gates':True,'source_sha256':sources}

def main():
 out=R/'native_attention_summary_100000.json'
 if out.exists():raise FileExistsError(out)
 historical=axis(R/'native_attention_100000_features/summary.json',R/'native_attention_100000_real_reference/summary.json',R/'native_attention_independent_100000/summary.json',R/'mauve_native_attention_100000/summary.json',[
  ('native6_30000',R/'native_attention_seed1_30000_n1024.json',R/'native_attention_matched_30000_n1024_clean_audit.json',30000),
  ('native6_60000',R/'native_attention_seed1_60000_n1024.json',R/'native_attention_seed1_60000_n1024_clean_audit.json',60000),
  ('native6_100000',R/'native_attention_seed1_100000_n1024.json',R/'native_attention_seed1_100000_n1024_clean_audit.json',100000)])
 fresh=axis(D/'features/summary.json',D/'real_reference/summary.json',D/'independent/summary.json',D/'mauve_real/summary.json',[
  ('native6_30000',OLD/'native.json',OLD/'clean_audit.json',30000),('native6_100000',D/'native100k.json',D/'clean_audit100k.json',100000)])
 completion=read(D/'gpu_completion.json');assert completion['status']=='complete' and completion['training_rng_exact_matches_sharedanchors100k']
 preserved=read(R/'native_attention_preserved_after_100k.json');assert preserved['all_archives_through60000_unchanged']
 parity=read(D/'parity100k_gate.json');assert all(parity[k] for k in ['teacher_tokens_bitwise','student_tokens_bitwise','per_sequence_metrics_bitwise'])
 overlap=read(D/'actual100k_overlap_gate.json');assert not any(overlap['whole_sequence_overlap'].values())
 result={'protocol':'Finalplannedfixed100k qualityendpoint, unchangedprimarynative6 architecture/recipe. HistoricalA20261117 compares30/60/100k; freshA20270111 comparesfixed30/100k. Explicitdifferentbudgets withinarchitecture, notreplacement for matched30kallocationcomparison. SameindependentB-as-P/C/realrefs. Noautomatictrainingbeyond100k. Reusedfresh30kinputstream confirmsindependencefromhistoricalA, nottrainingseedreplication. Bootstrapconditionaloncheckpoints; MMDSEconditionsonfixedrefs; MAUVE25primary26/27algorithmvariation notCI.','historical_A':historical,'fresh_A':fresh,'gates':{'exact_100k_old16_parity':True,'exact_teacher_and_scoring_protocol':True,'all_archives_through60000_unchanged':True,'whole_sequence_overlap':overlap,'training_rng_matches_shared100k':True},'source_sha256':{str(p):sha(p) for p in [Path(__file__),D/'gpu_completion.json',R/'native_attention_seed1/mlp_anchor6/completion_step100000.json',R/'native_attention_seed1/mlp_anchor6/continuation_60000_to_100000_execution.json']}}
 out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
