"""Add audit-only teacher metadata; preserve original evaluation and token arrays."""
import argparse,copy,hashlib,json,os
from pathlib import Path
import numpy as np

def audit_metadata(evaluation,teacher_tokens):
 if teacher_tokens.ndim!=2 or len(teacher_tokens)!=evaluation['args']['n']:raise ValueError('Teacher/evaluation sample count mismatch')
 entropy=[]
 for ids in teacher_tokens:
  _,count=np.unique(ids,return_counts=True);p=count/count.sum();entropy.append(float(-(p*np.log(p)).sum()))
 result=copy.deepcopy(evaluation);result['teacher']={'entropy':float(np.mean(entropy))}
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if a.out.exists():raise FileExistsError(a.out)
 d=json.loads(a.evaluation.read_text());teacher=None;sources={}
 for name in d['models']:
  path=a.evaluation.with_name(a.evaluation.stem+'_'+name+'.npz')
  with np.load(path) as data:
   if teacher is None:teacher=data['teacher_tokens'].copy()
   else:np.testing.assert_array_equal(teacher,data['teacher_tokens'])
  target=a.out.with_name(a.out.stem+'_'+name+'.npz')
  if target.exists():raise FileExistsError(target)
  os.link(path,target);sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 result=audit_metadata(d,teacher);result['audit_schema_adapter']={'original_evaluation':str(a.evaluation),'original_sha256':hashlib.sha256(a.evaluation.read_bytes()).hexdigest(),'token_sha256':sources,'change':'Add teacher entropy metadata only; original arrays and model metrics unchanged.'}
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
