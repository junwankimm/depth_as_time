"""Fixed10k no-exception feature extension with original cache re-extraction gate."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np

ROOT=Path('depth_as_time/results/continuation_20261103')
EVALUATION=ROOT/'no_exception_seed1_10000_n1024.json'
FEATURES=ROOT/'no_exception_features'
REAL=ROOT/'no_exception_real_reference'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_generation_arrays(full,prefix,original):
 if full['teacher_tokens'].shape!=(1024,128) or full['student_tokens'].shape!=(1024,128):raise ValueError('Expected native1024x128')
 np.testing.assert_array_equal(full['teacher_tokens'],original)
 for key in ['teacher_tokens','student_tokens']:np.testing.assert_array_equal(full[key][:256],prefix[key])
 return {'n256_prefix_teacher_and_student_exact':True,'all1024_original_teacher_tokens_exact':True}

def generate():
 import torch
 from depth_as_time import native_attention_no_exception as N,component_share as C,lens
 from depth_as_time import refine_component_ema as R
 from depth_as_time.eval_component_share import checked_metadata
 from depth_as_time.prepare_no_exception_audit import audit_metadata
 if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
 if EVALUATION.exists() or FEATURES.exists() or REAL.exists():raise FileExistsError('Use new extension outputs')
 directory=ROOT/'native_attention_no_exception_seed1/shared_mlp5';checkpoint=directory/'checkpoint_step10000.pt';metadata=json.loads((directory/'metadata.json').read_text());N.validate_metadata(metadata)
 state=torch.load(checkpoint,map_location='cpu',weights_only=False);checked_metadata(metadata,state['metadata'])
 if state['step']!=10000 or metadata['source_sha256']!=N.source_hashes():raise ValueError('Source/checkpoint mismatch')
 teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False);model=N.NoExceptionShared(teacher);params=R.unique_trainable(model)
 if params.keys()!=state['trainable'].keys():raise ValueError('Parameter keys mismatch')
 with torch.no_grad():
  for k,p in params.items():p.copy_(state['trainable'][k])
 target=EVALUATION.with_name(EVALUATION.stem+'_shared_mlp5.npz');C.evaluate(model,teacher,{'length':128,'vocab':30522},1024,8,20261117,target)
 with np.load(target) as d:full={k:v.copy() for k,v in d.items()}
 prefix_path=ROOT/'no_exception_matched_10000_shared_mlp5.npz'
 with np.load(prefix_path) as d:prefix={k:v.copy() for k,v in d.items()}
 reference=ROOT/'native_attention_seed1_10000_n1024_mlp_anchor6.npz'
 with np.load(reference) as d:original=d['teacher_tokens'].copy()
 gate=verify_generation_arrays(full,prefix,original)
 for key in ['kl','agreement']:np.testing.assert_array_equal(full[key][:256],prefix[key])
 for stem,variant in [('native_attention_neighbor_seed1_10000_n1024','mlp_anchor7'),('native_attention_importance_seed1_10000_n1024','mlp_anchor0')]:
  with np.load(ROOT/(stem+'_'+variant+'.npz')) as d:np.testing.assert_array_equal(full['teacher_tokens'],d['teacher_tokens'])
 row={'step':10000,'training_seed':1,'parameters':C.parameter_counts(model),'agreement':float(full['agreement'].mean()),'kl':float(full['kl'].mean()),'per_sequence_agreement':full['agreement'].tolist(),'per_sequence_kl':full['kl'].tolist(),'checkpoint_sha256':digest(checkpoint),'source_model':'shared_mlp5'}
 result={'args':{'n':1024,'batch_size':8,'seed':20261117,'step':10000},'models':{'shared_mlp5':row},'tokenizer':'google-bert/bert-base-uncased','actual_teacher_tokens_exact':True,'source_sha256':N.source_hashes(),'generation_gate':gate}
 result=audit_metadata(result,full['teacher_tokens']);C.write_json(EVALUATION,result)
 old_path=ROOT/'native_attention_importance_features/summary.json';old=json.loads(old_path.read_text());teacher_hash=hashlib.sha256(original.tobytes()).hexdigest()
 feature_dir=FEATURES/'features';feature_dir.mkdir(parents=True);REAL.mkdir();copied={};reference_record=None
 for record in old['feature_caches'].values():
  p=Path(record['path'])
  with np.load(p) as d:
   if json.loads(str(d['metadata']))!=record['metadata']:raise ValueError('Existing feature metadata changed')
  if record['metadata']['tokens_sha256']==teacher_hash:
   reference_record=record;continue  # Deliberately re-extract all originalA to gate this execution.
  q=feature_dir/p.name;os.link(p,q);copied[str(q)]=digest(p)
 if reference_record is None:raise ValueError('OriginalA feature cache missing')
 real=ROOT/'real_reference_mmd/reference_features.npz';os.link(real,REAL/'reference_features.npz')
 gate.update(prefix_path=str(prefix_path),prefix_sha256=digest(prefix_path),reference_path=str(reference),reference_sha256=digest(reference),existing_features=str(old_path),existing_features_sha256=digest(old_path),original_feature_record=reference_record,original_feature_sha256=digest(reference_record['path']),copied_cache_sha256=copied,real_cache_sha256=digest(real),helper_source_sha256=digest(__file__))
 C.write_json(ROOT/'no_exception_feature_generation_gate.json',gate)
 print('Fixed1024 generation and prefix/cache preparation passed',row['agreement'],flush=True)

def verify():
 gate=json.loads((ROOT/'no_exception_feature_generation_gate.json').read_text());new=json.loads((FEATURES/'summary.json').read_text());old=json.loads(Path(gate['existing_features']).read_text())
 if new['feature_protocol']!=old['feature_protocol'] or new['sigma2']!=old['sigma2']:raise ValueError('Protocol/bandwidth changed')
 for p,h in gate['copied_cache_sha256'].items():
  if digest(p)!=h:raise ValueError('Cached comparator changed')
 reference=gate['original_feature_record'];same=[x for x in new['feature_caches'].values() if x['metadata']['tokens_sha256']==reference['metadata']['tokens_sha256']]
 if len(same)!=1 or same[0]['metadata']!=reference['metadata']:raise ValueError('OriginalA feature metadata differs')
 with np.load(same[0]['path']) as a,np.load(reference['path']) as b:
  np.testing.assert_array_equal(a['features'],b['features']);np.testing.assert_array_equal(a['lengths'],b['lengths'])
 if digest(reference['path'])!=gate['original_feature_sha256']:raise ValueError('Original cache changed')
 gate.update(original_a_all1024_features_reextracted_bitwise_exact=True,status='complete',new_feature_summary_sha256=digest(FEATURES/'summary.json'))
 (ROOT/'no_exception_feature_exact_gate.json').write_text(json.dumps(gate,indent=2));print('All1024 original features re-extracted bitwise exactly',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['generate','verify']);a=p.parse_args();(generate if a.command=='generate' else verify)()
