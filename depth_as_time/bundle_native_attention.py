"""Matched n256 original-noise bundle for complementary sharing and existing controls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sequence_entropy(ids):
 values=[]
 for row in ids:
  _,count=np.unique(row,return_counts=True);prob=count/count.sum();values.append(float(-(prob*np.log(prob)).sum()))
 return float(np.mean(values))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--step',type=int,choices=[3000,10000],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 root=Path('depth_as_time/results/continuation_20261103');sources=[(root/f'native_attention_seed1_{a.step}.json','mlp_anchor6'),(root/f'native_attention_reference_seed1_{a.step}.json','anchor6'),(root/f'attention_capacity_seed1_{a.step}.json','attention_only')]
 result={'args':{'n':256,'batch_size':8,'seed':20261117,'step':a.step},'models':{},'teacher':{},'tokenizer':'google-bert/bert-base-uncased','source_evaluations_sha256':{},'protocol':'Same seed1 training budget; exact teacher-token arrays on common seed20261117 B8 n256 prefix. Capacities intentionally differ. Source-clean PPL scored on this common bundle; no speedup or attention-mediation inference.'}
 expected=None
 for path,name in sources:
  d=json.loads(path.read_text());assert d['args']['seed']==20261117 and d['args']['batch_size']==8 and d['args']['n']>=256
  source=path.with_name(path.stem+'_'+name+'.npz')
  with np.load(source) as arr:yt=arr['teacher_tokens'][:256];ys=arr['student_tokens'][:256]
  if expected is None:expected=yt.copy()
  else:np.testing.assert_array_equal(yt,expected)
  row=dict(d['models'][name]);assert row['step']==a.step and row['training_seed']==1
  row.pop('gen_ppl',None);row['per_sequence_agreement']=(ys==yt).mean(1).tolist();row['agreement']=float((ys==yt).mean());row['per_sequence_kl']=row['per_sequence_kl'][:256];row['kl']=float(np.mean(row['per_sequence_kl']))
  row['entropy']=sequence_entropy(ys);result['models'][name]=row
  target=a.out.with_name(a.out.stem+'_'+name+'.npz')
  if target.exists():raise FileExistsError(target)
  np.savez_compressed(target,teacher_tokens=yt,student_tokens=ys)
  result['source_evaluations_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();result['source_evaluations_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
 result['teacher']['entropy']=sequence_entropy(expected);result['actual_teacher_tokens_exact']=True
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:{m:v[m] for m in ['agreement','kl','entropy','parameters']} for k,v in result['models'].items()},indent=2))

if __name__=='__main__':main()
