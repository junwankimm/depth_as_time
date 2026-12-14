"""Pair transition/neighbor MLP exceptions with identical native attention capacity."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from depth_as_time.summarize_native_attention import paired_difference


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--step',type=int,choices=[3000,10000],required=True);p.add_argument('--root',type=Path,default=Path('depth_as_time/results/continuation_20261103'));a=p.parse_args();r=a.root
 out=r/f'native_attention_seed0_matched_{a.step}.json'
 if out.exists():raise FileExistsError(out)
 expected=None;rows={};sources={}
 for stem,name in [(f'native_attention_seed0_{a.step}','mlp_anchor6'),(f'native_attention_neighbor_seed0_{a.step}','mlp_anchor7')]:
  path=r/(stem+'.json');d=json.loads(path.read_text());assert d['args']['seed']==20261117 and d['args']['n']==256 and d['args']['batch_size']==8
  row=d['models'][name];assert row['training_seed']==0 and row['step']==a.step and row['parameters']=={'whole_model':85040186,'blocks':37830144,'trainable':37830144}
  tokenpath=r/(stem+'_'+name+'.npz')
  with np.load(tokenpath) as arr:yt=arr['teacher_tokens'];ys=arr['student_tokens']
  if expected is None:expected=yt.copy()
  else:np.testing.assert_array_equal(expected,yt)
  rows[name]=row;destination=out.with_name(out.stem+'_'+name+'.npz')
  if destination.exists():raise FileExistsError(destination)
  np.savez_compressed(destination,teacher_tokens=yt,student_tokens=ys)
  for source in [path,tokenpath]:sources[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
 cov=r/'commit_lm1b_seed20261117.npz';target=r/'native_attention_seed0_covariates_n256.npz'
 with np.load(cov) as c:
  np.testing.assert_array_equal(c['y'][:256],expected);saved={k:c[k][:256] for k in c.files}
 if target.exists():
  with np.load(target) as c:
   for k in saved:np.testing.assert_array_equal(c[k],saved[k])
 else:np.savez_compressed(target,**saved)
 sources[str(cov)]=hashlib.sha256(cov.read_bytes()).hexdigest()
 result={'args':{'n':256,'batch_size':8,'seed':20261117},'teacher':d['teacher'],'models':rows,'tokenizer':d['tokenizer'],'actual_teacher_tokens_exact':True,'equal_parameters_exact':True,'sources_sha256':sources,'covariates':'First256 rows of archivedn1024 seed20261117; exactteacher token gate. No newly selected strata.', 'protocol':'Prespecified seed0 replication of equal-capacity native6vs7; nativeattention allslots, ownMLP6vsownMLP7, same donor5,seed0 andsteps. Original hintedobjective unchanged; no causalphaseproof.'}
 result['native6_minus_native7']={k:paired_difference(rows['mlp_anchor6']['per_sequence_'+k],rows['mlp_anchor7']['per_sequence_'+k]) for k in ('agreement','kl')}
 out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result['native6_minus_native7'],indent=2))

if __name__=='__main__':main()
