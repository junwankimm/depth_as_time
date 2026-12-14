"""Exact common-noise threecell bundle: fixed10k repair pair and smaller native6 baseline."""
import hashlib,json,os
from pathlib import Path
import numpy as np

def main():
 r=Path('depth_as_time/results/continuation_20261103');out=r/'native_attention_repair_10000_n1024.json'
 if out.exists():raise FileExistsError(out)
 sources=[(r/f'native_attention_repair_extra{x}_10000_n1024.json',f'mlp6_extra{x}') for x in (11,0)]+[(r/'native_attention_seed1_10000_n1024.json','mlp_anchor6')]
 result={'args':{'n':1024,'batch_size':8,'seed':20261117,'step':10000},'models':{},'tokenizer':'google-bert/bert-base-uncased','source_sha256':{},'protocol':'Fixed10k seed1 repairpair own6+11 vsown6+0, equal3MLPcapacity; smaller2MLPown6 reference. Exactcommonnoise/teacherarrays. No slotsearch or automaticextension.'}
 teacher=None
 for p,name in sources:
  d=json.loads(p.read_text());assert d['args']['n']==1024 and d['args']['seed']==20261117 and d['args']['batch_size']==8
  row=d['models'][name];assert row['step']==10000 and row['training_seed']==1
  path=p.with_name(p.stem+'_'+name+'.npz')
  with np.load(path) as a:
   yt,ys=a['teacher_tokens'],a['student_tokens'];assert yt.shape==ys.shape==(1024,128)
   np.testing.assert_array_equal((yt==ys).mean(1),row['per_sequence_agreement'])
   if teacher is None:teacher=yt.copy();result['teacher']=d['teacher']
   else:np.testing.assert_array_equal(teacher,yt)
  result['models'][name]=row
  for q in (p,path):result['source_sha256'][str(q)]=hashlib.sha256(q.read_bytes()).hexdigest()
  os.link(path,out.with_name(out.stem+'_'+name+'.npz'))
 assert result['models']['mlp6_extra11']['parameters']==result['models']['mlp6_extra0']['parameters']=={'whole_model':89762618,'blocks':42552576,'trainable':42552576}
 result['actual_teacher_tokens_exact']=True;out.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
