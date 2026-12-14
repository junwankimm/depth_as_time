"""Pair transition/neighbor MLP exceptions with identical native attention capacity."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_native_attention import paired_difference


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--step',type=int,choices=[3000,10000],required=True);p.add_argument('--root',type=Path,default=Path('depth_as_time/results/continuation_20261103'));a=p.parse_args();r=a.root
 out=r/f'native_attention_owt_neighbor_matched_{a.step}.json'
 if out.exists():raise FileExistsError(out)
 expected=None;rows={};sources={}
 for stem,name in [(f'native_attention_owt_seed1_{a.step}','mlp_anchor4'),(f'native_attention_owt_neighbor_seed1_{a.step}','mlp_anchor5')]:
  path=r/(stem+'.json');d=json.loads(path.read_text());assert d['args']['seed']==20261117 and d['args']['n']==256 and d['args']['batch_size']==2
  row=d['models'][name];assert row['training_seed']==1 and row['step']==a.step and row['parameters']=={'whole_model':115374418,'blocks':37830144,'trainable':37830144}
  tokenpath=r/(stem+'_'+name+'.npz')
  with np.load(tokenpath) as arr:yt=arr['teacher_tokens'];ys=arr['student_tokens']
  if expected is None:expected=yt.copy()
  else:np.testing.assert_array_equal(expected,yt)
  np.testing.assert_array_equal((yt==ys).mean(1),row['per_sequence_agreement']);assert yt.shape==ys.shape==(256,1024)
  cut=int(name[-1]);assert row['attention_assignment']==list(range(12)) and row['mlp_assignment']==[3]*cut+[cut]+[3]*(11-cut)
  rows[name]=row;destination=out.with_name(out.stem+'_'+name+'.npz')
  if destination.exists():raise FileExistsError(destination)
  np.savez_compressed(destination,teacher_tokens=yt,student_tokens=ys)
  for source in [path,tokenpath]:sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
 cov=r/'commit_owt_seed20261117.npz';target=r/'native_attention_owt_neighbor_covariates_n256.npz'
 with np.load(cov) as c:
  np.testing.assert_array_equal(c['y'][:256],expected);saved={k:c[k][:256] for k in c.files}
 if target.exists():
  with np.load(target) as c:
   for k in saved:np.testing.assert_array_equal(c[k],saved[k])
 else:np.savez_compressed(target,**saved)
 sources[str(cov)]=hashlib.sha256(cov.read_bytes()).hexdigest()
 result={'args':{'n':256,'batch_size':2,'seed':20261117},'teacher':d['teacher'],'models':rows,'tokenizer':d['tokenizer'],'actual_teacher_tokens_exact':True,'equal_parameters_exact':True,'sources_sha256':sources,'covariates':'First256 rows of archivedn1024 seed20261117; exactteacher token gate. No newly selected strata.', 'protocol':'Prespecified OWT seed1 equal-capacity native4vs5; native attention all slots, own MLP4 vs own MLP5, same donor3, seed1 and steps. Original hintedobjective unchanged; no causalphaseproof.'}
 result['native4_minus_native5']={k:paired_difference(rows['mlp_anchor4']['per_sequence_'+k],rows['mlp_anchor5']['per_sequence_'+k]) for k in ('agreement','kl')}
 out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result['native4_minus_native5'],indent=2))

if __name__=='__main__':main()
