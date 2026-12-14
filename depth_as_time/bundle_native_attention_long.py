"""Immutable matched30k n1024 budget comparison; reuse exact archived baselines."""
import hashlib,json
from pathlib import Path
import numpy as np
r=Path('depth_as_time/results/continuation_20261103');out=r/'native_attention_matched_30000_n1024.json'
if out.exists():raise FileExistsError(out)
rows={};expected=None;sources={};original=None
for stem,names in [('native_attention_seed1_30000_n1024',['mlp_anchor6']),('quality_seed1_30000',['anchor6','anchor7']),('attention_capacity_seed1_30000',['attention_only'])]:
 p=r/(stem+'.json');d=json.loads(p.read_text());assert d['args']['seed']==20261117 and d['args']['n']==1024 and d['args']['batch_size']==8
 for name in names:
  row=dict(d['models'][name]);assert row['step']==30000 and row['training_seed']==1;row.pop('gen_ppl',None);rows[name]=row;tp=r/(stem+'_'+name+'.npz')
  with np.load(tp) as a:yt=a['teacher_tokens'];ys=a['student_tokens']
  assert yt.shape==ys.shape==(1024,128)
  if expected is None:expected=yt.copy();original=dict(d['teacher']);original.pop('gen_ppl',None)
  else:np.testing.assert_array_equal(expected,yt)
  target=out.with_name(out.stem+'_'+name+'.npz')
  if target.exists():raise FileExistsError(target)
  np.savez_compressed(target,teacher_tokens=yt,student_tokens=ys)
  sources[str(tp)]=hashlib.sha256(tp.read_bytes()).hexdigest()
 sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
result={'args':{'n':1024,'seed':20261117,'batch_size':8},'teacher':original,'models':rows,'tokenizer':'google-bert/bert-base-uncased','actual_teacher_tokens_exact':True,'source_sha256':sources,'protocol':'Matchedseed1/30k andcommon1024noise; capacities differ. FreshcleanPPL scoring oncommonarrays; originalhistoricalqualityvaluesremoved.'}
out.write_text(json.dumps(result,indent=2,allow_nan=False))
