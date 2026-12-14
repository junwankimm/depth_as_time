"""Read-only paired quality bundle: phase/native/anchor0 at10k plus anchor0 at3k."""
import hashlib,json,os
from pathlib import Path
import numpy as np

def main():
 r=Path('depth_as_time/results/continuation_20261103')
 for domain,cut in [('lm',6),('owt',4)]:
  phase=r/f'phase_{domain}_seed0_10000.json'
  native=Path('depth_as_time/results/mechanism_audit/anchor_own_seed0_quality_10000.json') if domain=='lm' else r/'owt_quality_seed0_10000.json'
  prefix='lm1b' if domain=='lm' else 'owt'
  sources=[(f'phase{cut}',phase,f'phase{cut}'),(f'anchor{cut}',native,f'anchor{cut}'),('anchor0',r/f'{prefix}_damage_anchor0_seed0_10000.json','anchor0'),('anchor0_3000',r/f'{prefix}_damage_anchor0_seed0_3000.json','anchor0')]
  out=r/f'phase_{domain}_10000_matched_quality.json';result=json.loads(phase.read_text());result['models']={};reference=None;links=[]
  for label,path,key in sources:
   d=json.loads(path.read_text())
   for k in ('seed','n','batch_size'):
    if d['args'][k]!=result['args'][k]:raise ValueError('Sampling convention mismatch')
   tokens=path.with_name(path.stem+'_'+key+'.npz')
   with np.load(tokens) as a:
    if reference is None:reference=a['teacher_tokens'].copy()
    np.testing.assert_array_equal(reference,a['teacher_tokens'])
   row=d['models'][key]
   if row['parameters']['trainable']!=11877888 or row['training_seed']!=0:raise ValueError('Training seed or capacity differs')
   if row['step']!=(3000 if label.endswith('_3000') else 10000):raise ValueError('Checkpoint step mismatch')
   result['models'][label]=row;links.append((tokens,out.with_name(out.stem+'_'+label+'.npz')))
  result['protocol']='Native, anchor0 and phase at10k plus anchor0 at3k; one identical evaluated teacher-noise stream per domain, seed0 training and equal capacity. The3k native/phase audits are retained separately and reused in the joint report.'
  result['source_evaluations_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for _,path,_ in sources}
  for source,target in links:os.link(source,target)
  with out.open('x') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
