"""Fixed-subset token-energy concentration and local versus global alignment."""
import argparse,json,hashlib,os
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
 import torch
 import torch.nn.functional as F
 from depth_as_time import lens
 from depth_as_time.component_share import ComponentShared
 from depth_as_time.probe_compressed_trajectory import student_states,hidden_geometry,check_tokens
 teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False)
 root=Path('depth_as_time/results/continuation_20261103');run=Path('depth_as_time/results/mechanism_audit/share_confirm_seed1')
 models={};hashes={}
 for variant in ('anchor6','anchor7'):
  path=run/variant/'checkpoint_step100000.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
  model=ComponentShared(teacher,variant,donor=5,fold_batch_size=8)
  with torch.no_grad():
   for n,q in model.named_parameters():
    if q.requires_grad:q.copy_(ck['trainable'][n])
  models[variant]=model.eval().requires_grad_(False);hashes[variant]=hashlib.sha256(path.read_bytes()).hexdigest()
 g=torch.Generator(device='cuda').manual_seed(20261117);records={v:{k:[] for k in ('energy','raw_cosine','centered_cosine','norm_ratio')} for v in models};energy=[];targets=[]
 with torch.no_grad():
  for start in (0,8):
   z=torch.randn(8,128,30522,device='cuda',generator=g);hs,c=lens.hidden_states(teacher,z,0.,1.)
   teacher_tokens=lens.readout_logits(teacher,hs[-1],c).argmax(-1)
   targets.append(teacher_tokens.cpu().numpy());energy.append(torch.stack([h.float().square().sum(-1) for h in hs],1).cpu().numpy())
   for v,m in models.items():
    lp,sh,_=student_states(m,z)
    with np.load(root/f'quality_seed1_100000_{v}.npz') as archive:
     check_tokens(teacher_tokens.cpu().numpy(),archive['teacher_tokens'][start:start+8],v+' teacher')
     check_tokens(lp.argmax(-1).cpu().numpy(),archive['student_tokens'][start:start+8],v+' student')
    batch={k:[] for k in records[v]}
    for h,t in zip(sh,hs):
     h,t=h.float(),t.float();hn=h.square().sum(-1);tn=t.square().sum(-1)
     hc,tc=h-h.mean(-1,keepdim=True),t-t.mean(-1,keepdim=True)
     batch['energy'].append(hn);batch['raw_cosine'].append(F.cosine_similarity(h,t,dim=-1));batch['centered_cosine'].append(F.cosine_similarity(hc,tc,dim=-1));batch['norm_ratio'].append((hn/tn.clamp_min(1e-12)).sqrt())
    for k,values in batch.items():records[v][k].append(torch.stack(values,1).cpu().numpy())
 a.out.mkdir(parents=True,exist_ok=False);e=np.concatenate(energy);y=np.concatenate(targets);special=np.isin(y,[0,100,101,102,103]);rows=[]
 for d in range(13):
  ed=e[:,d,:];ordered=np.sort(ed,axis=1)[:,::-1];total=ed.sum(1)
  row={'depth':d,'source_special_token_fraction':float(special.mean()),'source_special_energy_fraction':float((ed*special).sum()/ed.sum()),'mean_sequence_special_energy_fraction':float(((ed*special).sum(1)/total).mean())}
  for pct in (1,5,10):
   count=int(np.ceil(128*pct/100));row[f'top{pct}percent_count_per_sequence']=count;row[f'top{pct}percent_mean_sequence_energy_fraction']=float((ordered[:,:count].sum(1)/total).mean())
  rows.append(row)
 result={'protocol':'First16 exact archived sequences, independent evaluation generator seed20261117 B8; all endpoints exact. Source-special mask uses original endpoint IDs0,100,101,102,103. Top energy fractions select positions within each sequence, ceil(percent*128). Quantiles pool all16x128 positions; no filtering on student correctness.',
  'job_id':os.environ['SLURM_JOB_ID'],'checkpoint_sha256':hashes,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'teacher':rows,'models':{}}
 arrays={'teacher_energy':e,'teacher_tokens':y}
 for v,record in records.items():
  data={k:np.concatenate(values) for k,values in record.items()};arrays.update({v+'_'+k:arr for k,arr in data.items()});summaries=[]
  for d in range(13):
   row={'depth':d,'mean_per_token_raw_cosine':float(data['raw_cosine'][:,d].mean()),'mean_per_token_centered_cosine':float(data['centered_cosine'][:,d].mean()),
    'norm_ratio_quantile_levels':[0,.01,.05,.25,.5,.75,.95,.99,1], 'norm_ratio_quantiles':np.quantile(data['norm_ratio'][:,d],[0,.01,.05,.25,.5,.75,.95,.99,1]).tolist()}
   hn=data['energy'][:,d];tn=e[:,d];dot=data['raw_cosine'][:,d]*np.sqrt(hn*tn)
   row['mean_sequence_global_cosine']=float((dot.sum(1)/np.sqrt(hn.sum(1)*tn.sum(1))).mean());summaries.append(row)
  result['models'][v]=summaries
 np.savez(a.out/'token_arrays.npz',**arrays);(a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'token_diagnostic_complete':str(a.out)}),flush=True)
if __name__=='__main__':main()
