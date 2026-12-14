"""Fixed100k quality trajectory; no modelselection or new training recipe."""
import argparse,hashlib,importlib.util,json,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
R=Path('depth_as_time/results/continuation_20261103');OLD=R/'fresh_allocation_confirm_seed20270111';D=R/'native_attention_100k_fresh_seed20270111'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_sources():
 for p,h in json.loads((R/'native_attention_100k_evaluation_source/source_manifest.json').read_text()).items():assert sha(p)==h,p

def evaluate(seed,n,reference,variant,out):
 spec=importlib.util.spec_from_file_location('validated_fresh_native_evaluator',OLD/'native_evaluator.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 mod.evaluate(SimpleNamespace(run=R/'native_attention_seed1',variant='mlp_anchor6',checkpoint_name='checkpoint_step100000.pt',n=n,reference=reference,quality=False,out=out,evaluation_seed=seed,reference_variant=variant))
 d=json.loads(out.read_text());assert d['models']['mlp_anchor6']['step']==100000
 d['execution_source_sha256']={str(p):sha(p) for p in [Path(__file__),OLD/'native_evaluator.py']};d['quality_budget_scope']='Fixed100k trajectory; fresh30k is withinarchitecture differentbudget comparator.';out.write_text(json.dumps(d,indent=2,allow_nan=False))

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['parity','generate','caches','finish']);a=p.parse_args();validate_sources()
 if a.stage=='parity':
  assert os.environ.get('SLURM_JOB_ID');evaluate(20261117,16,R/'quality_seed1_30000.json','anchor6',D/'parity100k.json')
  with np.load(D/'parity100k_mlp_anchor6.npz') as x,np.load(R/'native_attention_seed1_100000_n1024_mlp_anchor6.npz') as y:
   for k in ['teacher_tokens','student_tokens']:np.testing.assert_array_equal(x[k],y[k][:16])
  x=json.loads((D/'parity100k.json').read_text())['models']['mlp_anchor6'];y=json.loads((R/'native_attention_seed1_100000_n1024.json').read_text())['models']['mlp_anchor6']
  for k in ['per_sequence_agreement','per_sequence_kl']:np.testing.assert_array_equal(x[k],y[k][:16])
  (D/'parity100k_gate.json').write_text(json.dumps({'teacher_tokens_bitwise':True,'student_tokens_bitwise':True,'per_sequence_metrics_bitwise':True,'n':16,'seed':20261117,'step':100000}))
 elif a.stage=='generate':
  assert all(json.loads((D/'parity100k_gate.json').read_text())[k] for k in ['teacher_tokens_bitwise','student_tokens_bitwise','per_sequence_metrics_bitwise'])
  evaluate(20270111,1024,OLD/'native.json','mlp_anchor6',D/'native100k.json')
  gate=json.loads((D/'predeclared_overlap_gate.json').read_text())
  with np.load(D/'native100k_mlp_anchor6.npz') as a,np.load(OLD/'native_mlp_anchor6.npz') as b:np.testing.assert_array_equal(a['teacher_tokens'],b['teacher_tokens']);fresh={sha_row.tobytes() for sha_row in a['teacher_tokens']}
  overlaps={}
  for name,record in gate['references'].items():
   assert sha(record['path'])==record['sha256']
   if name=='freshA':continue
   with np.load(record['path']) as z:overlaps[name]=len(fresh&{row.tobytes() for row in z[record['key']]})
  assert not any(overlaps.values()),overlaps
  (D/'actual100k_overlap_gate.json').write_text(json.dumps({'same_fresh_teacher_tokens_as_fixed30k':True,'whole_sequence_overlap':overlaps,'predeclared_gate_sha256':sha(D/'predeclared_overlap_gate.json')},indent=2))
 elif a.stage=='caches':
  for target,source in [(R/'native_attention_100000_features',R/'native_attention_60000_features'),(D/'features',OLD/'features')]:
   dest=target/'features';dest.mkdir(parents=True,exist_ok=False)
   for row in json.loads((source/'summary.json').read_text())['feature_caches'].values():
    sourcepath=Path(row['path']);os.link(sourcepath,dest/sourcepath.name)
  for real in [R/'native_attention_100000_real_reference',D/'real_reference']:
   real.mkdir(exist_ok=False);os.link(R/'real_reference_mmd/reference_features.npz',real/'reference_features.npz')
 else:
  for folder in [R/'native_attention_100000_features',R/'native_attention_100000_real_reference',D/'features',D/'real_reference']:assert (folder/'summary.json').exists()
  assert json.loads((R/'native_attention_preserved_after_100k.json').read_text())['all_archives_through60000_unchanged']
  import torch
  new=torch.load(R/'native_attention_seed1/mlp_anchor6/checkpoint_step100000.pt',map_location='cpu',weights_only=False)
  for anchor in [6,7]:
   old=torch.load(Path(f'depth_as_time/results/mechanism_audit/share_confirm_seed1/anchor{anchor}/checkpoint_step100000.pt'),map_location='cpu',weights_only=False);assert torch.equal(new['generator'],old['generator']);del old
  (D/'gpu_completion.json').write_text(json.dumps({'status':'complete','job_id':os.environ['SLURM_JOB_ID'],'execution_source_manifest_sha256':sha(R/'native_attention_100k_evaluation_source/source_manifest.json'),'checkpoint_sha256':sha(R/'native_attention_seed1/mlp_anchor6/checkpoint_step100000.pt'),'training_rng_exact_matches_sharedanchors100k':True},indent=2))
if __name__=='__main__':main()
