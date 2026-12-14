"""Small fixed-subset diagnostic of unweighted versus learned-weight LayerNorm."""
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
 g=torch.Generator(device='cuda').manual_seed(20261117);records={v:[] for v in models};energy=[];lnenergy=[]
 with torch.no_grad():
  for start in (0,8):
   z=torch.randn(8,128,30522,device='cuda',generator=g);hs,c=lens.hidden_states(teacher,z,0.,1.)
   teacher_tokens=lens.readout_logits(teacher,hs[-1],c).argmax(-1)
   energy.append(torch.stack([h.float().square().sum((0,1)) for h in hs]).cpu().numpy())
   lnenergy.append(torch.stack([F.layer_norm(h.float(),[768]).square().sum((0,1)) for h in hs]).cpu().numpy())
   for v,m in models.items():
    lp,sh,_=student_states(m,z)
    with np.load(root/f'quality_seed1_100000_{v}.npz') as archive:
     check_tokens(teacher_tokens.cpu().numpy(),archive['teacher_tokens'][start:start+8],v+' teacher')
     check_tokens(lp.argmax(-1).cpu().numpy(),archive['student_tokens'][start:start+8],v+' student')
    rows=[]
    for h,t in zip(sh,hs):
     un_h,un_t=F.layer_norm(h.float(),[768]),F.layer_norm(t.float(),[768])
     weighted_h,weighted_t=m.backbone.output_layer.norm_final(h),teacher.output_layer.norm_final(t)
     torch.testing.assert_close(weighted_t,un_t*teacher.output_layer.norm_final.weight,rtol=0,atol=0)
     rows.append([float(x.mean()) for x in (*hidden_geometry(h,t)[:2],*hidden_geometry(un_h,un_t)[:2],*hidden_geometry(weighted_h,weighted_t)[:2])])
    records[v].append(rows)
  w=teacher.output_layer.norm_final.weight.float();_,scale=teacher.output_layer.adaLN_modulation(c).chunk(2,-1)
  effective=w*(1+scale[0]);linear=teacher.output_layer.linear.weight.float().square().sum(0).sqrt()
 a.out.mkdir(parents=True,exist_ok=False)
 e=np.sum(energy,axis=0);u=np.sum(lnenergy,axis=0);weight=w.cpu().numpy();eff=effective.cpu().numpy();column=linear.cpu().numpy()
 np.savez(a.out/'channel_arrays.npz',teacher_raw_energy=e,teacher_unweighted_ln_energy=u,norm_weight=weight,effective_head_scale=eff,linear_column_norm=column)
 summaries=[]
 for d in range(13):
  ids=np.argsort(e[d])[::-1][:8]
  summaries.append({'depth':d,'top8_raw_energy_fraction':float(e[d,ids].sum()/e[d].sum()),'top8_channels':ids.tolist(),'top8_norm_weights':weight[ids].tolist(),
   'top8_unweighted_ln_energy_fraction':float(u[d,ids].sum()/u[d].sum()),'top8_weighted_ln_energy_fraction':float((u[d,ids]*weight[ids]**2).sum()/(u[d]*weight**2).sum()),
   'top8_effective_head_diagonal_energy_fraction':float((u[d,ids]*(eff[ids]*column[ids])**2).sum()/(u[d]*(eff*column)**2).sum())})
 report={'protocol':'First16 fixed archived sequences; B8 seed20261117. All original/student endpoint tokens exact. Actual learned LayerNorm equals unweighted normalization times weight exactly. Effective diagonal head energy ignores cross-channel covariance and is descriptive only.',
  'job_id':os.environ['SLURM_JOB_ID'],'checkpoint_sha256':hashes,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  'metric_order':['raw_mse','raw_cosine','unweighted_ln_mse','unweighted_ln_cosine','weighted_ln_mse','weighted_ln_cosine'],
  'models':{v:np.mean(rows,axis=0).tolist() for v,rows in records.items()},'channels':summaries}
 (a.out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({'channel_diagnostic_complete':str(a.out)}),flush=True)
if __name__=='__main__':main()
