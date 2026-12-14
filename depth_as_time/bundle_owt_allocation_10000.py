"""Paired OWT seed1 allocation cells and lower-capacity native anchor at10k."""
import hashlib,json,os
from pathlib import Path
import numpy as np

def entropy(ids):
 values=[]
 for row in ids:
  _,counts=np.unique(row,return_counts=True);p=counts/counts.sum();values.append(float(-(p*np.log(p)).sum()))
 return float(np.mean(values))

def main():
 r=Path('depth_as_time/results/continuation_20261103');out=r/'owt_allocation_seed1_10000.json'
 if out.exists():raise FileExistsError(out)
 sources=[(r/'native_attention_owt_seed1_10000.json','mlp_anchor4',115374418,37830144),(r/'attention_capacity_owt_seed1_10000.json','attention_only',136646482,59102208),(r/'owt_native_seed1_10000.json','anchor4',89422162,11877888)]
 result={'args':{'n':256,'batch_size':2,'seed':20261117,'step':10000},'models':{},'teacher':{},'tokenizer':'openai-community/gpt2','source_evaluations_sha256':{},
  'protocol':'Fixed OWT allocation comparison: 12 native attention sets+2 MLPs versus1 shared attention set+12 native MLPs. Same seed1, B2,3k recipe and training noises; capacities intentionally differ. Lower-capacity native anchor4 is separate context. Actual evaluated teacher arrays are identical; no language-exclusive or causal context claim.'}
 reference=None;links=[]
 for path,name,total,trainable in sources:
  data=json.loads(path.read_text());assert data['args']['seed']==20261117 and data['args']['batch_size']==2 and data['args']['n']==256
  npz=path.with_name(path.stem+'_'+name+'.npz')
  with np.load(npz) as a:yt=a['teacher_tokens'].copy();ys=a['student_tokens'].copy()
  assert yt.shape==ys.shape==(256,1024)
  if reference is None:reference=yt
  else:np.testing.assert_array_equal(reference,yt)
  row=dict(data['models'][name]);assert row['step']==10000 and row['training_seed']==1
  assert row['parameters']['whole_model']==total and row['parameters']['trainable']==trainable
  np.testing.assert_allclose((ys==yt).mean(1),row['per_sequence_agreement'],atol=1e-8)
  row['entropy']=entropy(ys);result['models'][name]=row;links.append((npz,out.with_name(out.stem+'_'+name+'.npz')))
  result['source_evaluations_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
  result['source_evaluations_sha256'][str(npz)]=hashlib.sha256(npz.read_bytes()).hexdigest()
 for source,destination in links:os.link(source,destination)
 result['teacher']['entropy']=entropy(reference);result['actual_teacher_tokens_exact']=True
 result['teacher_tokens_sha256']=hashlib.sha256(reference.tobytes()).hexdigest()
 with out.open('x') as f:json.dump(result,f,indent=2)
 print({name:{k:row[k] for k in ('agreement','kl','entropy','parameters')} for name,row in result['models'].items()},flush=True)

if __name__=='__main__':main()
