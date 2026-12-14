"""Fixed OWT standard-sharing baseline with all existing matched comparators."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_native_attention import paired_difference
CELLS=[('owt_no_exception_seed1','shared_mlp3',110651986,33107712),('native_attention_owt_seed1','mlp_anchor4',115374418,37830144),('native_attention_owt_neighbor_seed1','mlp_anchor5',115374418,37830144),('attention_capacity_owt_seed1','attention_only',136646482,59102208)]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--step',type=int,choices=[3000,10000],required=True);a=p.parse_args();r=a.root
 out=r/f'owt_no_exception_matched_{a.step}.json'
 if out.exists():raise FileExistsError(out)
 rows={};arrays={};sources={};expected=None;teacher=None
 for stem,name,whole,trainable in CELLS:
  path=r/f'{stem}_{a.step}.json';d=json.loads(path.read_text());args=d['args']
  assert args['n']==256 and args['batch_size']==2 and args['seed']==20261117
  row=d['models'][name];assert row['step']==a.step and row['parameters']=={'whole_model':whole,'blocks':trainable,'trainable':trainable}
  assert row['training_seed']==1 and row['teacher']=='FMLM-B-OWT' and row['donor']==3 and row['fold_batch_size']==2
  tokenpath=r/f'{stem}_{a.step}_{name}.npz'
  with np.load(tokenpath) as f:yt=f['teacher_tokens'].copy();ys=f['student_tokens'].copy()
  assert yt.shape==ys.shape==(256,1024)
  np.testing.assert_array_equal((yt==ys).mean(1),row['per_sequence_agreement'])
  for metric in ['agreement','kl']:assert np.isclose(np.mean(row['per_sequence_'+metric]),row[metric],rtol=0,atol=1e-12)
  if expected is None:expected=yt;teacher=d['teacher']
  else:np.testing.assert_array_equal(expected,yt)
  rows[name]=row;arrays[name]=(yt,ys)
  for source in [path,tokenpath]:sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
 for name,(yt,ys) in arrays.items():
  dest=out.with_name(out.stem+'_'+name+'.npz')
  if dest.exists():raise FileExistsError(dest)
  np.savez_compressed(dest,teacher_tokens=yt,student_tokens=ys)
 contrasts={}
 for label,first,second in [('native4_minus_one_mlp','mlp_anchor4','shared_mlp3'),('one_mlp_minus_attention_only','shared_mlp3','attention_only')]:
  contrasts[label]={metric:paired_difference(rows[first]['per_sequence_'+metric],rows[second]['per_sequence_'+metric]) for metric in ['agreement','kl']}
 result={'args':{'n':256,'batch_size':2,'seed':20261117,'step':a.step},'teacher':teacher,'models':rows,'tokenizer':'openai-community/gpt2','actual_teacher_tokens_exact':True,'fidelity_reconstructed':True,'sources_sha256':sources,'comparisons':contrasts,'protocol':'Fixed OWT one-MLP3 standard baseline; native4-minus-oneMLP primary at10k,3k secondary. Same trainingseed1/B2/recipe and actual evaluation noise. Different capacity; native4/native5 equal-capacity ranking is separate. No speed/semantic/quality-equivalence claim.'}
 out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(contrasts,indent=2))
if __name__=='__main__':main()
