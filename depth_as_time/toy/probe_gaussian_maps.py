"""Frozen Gaussian-direction denoising/transport and time-resolution audit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
try:
    from .probe_matched_components import center_span_projector
    from .diagnose_gaussian_semigroup import gaussian_variance, exact_delta_coefficient
except ImportError:
    from probe_matched_components import center_span_projector
    from diagnose_gaussian_semigroup import gaussian_variance, exact_delta_coefficient


def response_statistics(x, y, expected_slope):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    xc=x-x.mean(0);yc=y-y.mean(0)
    slope=float((xc*yc).sum()/(xc*xc).sum())
    residual=float(((yc-expected_slope*xc)**2).sum()/((xc*xc).sum()))
    return {'slope':slope,'expected_slope':float(expected_slope),
            'slope_ratio':slope/expected_slope if expected_slope>0 else None,
            'error_per_unit_input_variance':residual,
            'nonlinear_residual_per_unit_input_variance':float(((yc-slope*xc)**2).sum()/(xc*xc).sum())}


def adjacent_changes(values):
    rows=[]
    for previous,current in zip(values[:-1],values[1:]):
        delta=current.astype(np.float64)-previous.astype(np.float64)
        rows.append({'max_abs':float(abs(delta).max()),'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(previous),1e-30)),
                     'fraction_exactly_equal':float(np.mean(current==previous))})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--n-samples',type=int,default=128);args=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU audit requires Slurm')
    if args.out.exists():raise FileExistsError(args.out)
    here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),str(here.parent)]
    import torch
    import torch.nn.functional as F
    import toy
    from smoothed_prior import SmoothedCategoricalPrior
    from experiment_resume import load_completed_cell
    args.out.mkdir(parents=True);archive=args.out/'sources';archive.mkdir()
    sources=[Path(__file__),here/'probe_matched_components.py',here/'diagnose_gaussian_semigroup.py',here/'toy.py',here/'smoothed_prior.py',here/'train_matched_mse.py',here.parent.parent/'models/dit.py']
    hashes={}
    for source in sources:
        contents=source.read_bytes();(archive/source.name).write_bytes(contents);hashes[str(source)]=hashlib.sha256(contents).hexdigest()
    from train_matched_mse import IdentityTime
    first=load_completed_cell(args.checkpoint_dir,'raw_joint_sigma0.25_s0')
    coordinate=first['args'].get('time_coordinate','categorical')
    lut=IdentityTime() if coordinate=='physical' else toy.GPUTimeLUT(16,'cuda');times=[0.,.5,.8,.9,.95,.99,1.]
    actual_tau=lut.t_to_tau(torch.tensor(times,device='cuda')).cpu().tolist()
    summary={'job_id':os.environ['SLURM_JOB_ID'],'source_sha256':hashes,'physical_times':times,'conditioning_tau':actual_tau,'time_coordinate':coordinate,
             'float32_matmul_precision':torch.get_float32_matmul_precision(),'models':[]}
    tick=time.monotonic()
    with torch.no_grad():
        for coupling in ('joint','product'):
            tag=f'raw_{coupling}_sigma0.25_s0';metadata=load_completed_cell(args.checkpoint_dir,tag)
            cfg=argparse.Namespace(**metadata['args']);cfg.length=8
            book=metadata['codebook'];mean=np.eye(16)[book].mean(0);orth=np.eye(16)[None]-center_span_projector(book,16)
            prior=SmoothedCategoricalPrior(book,16,coupling,.25).torch('cuda')
            generator=torch.Generator(device='cuda').manual_seed(1021)
            clean=prior.sample(args.n_samples,generator=generator)
            noise=torch.randn(clean.shape,device='cuda',generator=generator)
            fixed=.1*noise+.9*clean
            for stage in ('flm','fmlm'):
                path=args.checkpoint_dir/(tag+'_'+stage+'.pt')
                model=toy.make_dit(cfg,16,stage);model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True));model.eval()
                queries=[(t,t) for t in times]
                if stage=='fmlm':queries += [(0.,t) for t in times[1:]]+[(s,1.) for s in times[1:-1]]
                rows=[]
                for s,t in queries:
                    x=(1-s)*noise+s*clean
                    st=lut.t_to_tau(torch.full((args.n_samples,),s,device='cuda'))
                    tt=lut.t_to_tau(torch.full((args.n_samples,),t,device='cuda'))
                    y=model(x,st,tt if stage=='fmlm' else None).float()
                    xp=np.einsum('blv,lvw->blw',x.cpu().numpy()-s*mean,orth)
                    yp=np.einsum('blv,lvw->blw',y.cpu().numpy()-mean,orth)
                    coefficient=s*.25**2/gaussian_variance(s) if s==t else exact_delta_coefficient(s,t)
                    row={'s':s,'t':t,'tau_s':float(st[0]),'tau_t':float(tt[0]),**response_statistics(xp,yp,coefficient)}
                    rows.append(row)
                conditions=[];modulations=[];fixed_outputs=[]
                for t in times:
                    tau=lut.t_to_tau(torch.full((args.n_samples,),t,device='cuda'))
                    emb=model.sigma_map(tau)
                    if stage=='fmlm':emb=emb+model.sigma_map_prime(tau)
                    condition=F.silu(emb);conditions.append(condition[0].cpu().numpy())
                    with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):
                        mods=torch.cat([block.adaLN_modulation(condition)[0].float() for block in model.blocks])
                    modulations.append(mods.cpu().numpy())
                    fixed_outputs.append(model(fixed,tau,tau if stage=='fmlm' else None).float().cpu().numpy())
                record={'tag':tag,'stage':stage,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'queries':rows,'adjacent_diagonal_condition_changes':adjacent_changes(conditions),
                        'adjacent_actual_bf16_modulation_changes':adjacent_changes(modulations),
                        'adjacent_fixed_input_diagonal_output_changes':adjacent_changes(fixed_outputs)}
                summary['models'].append(record)
                print(tag,stage,json.dumps(rows),flush=True)
                del model
    summary['seconds']=time.monotonic()-tick
    with (args.out/'summary.json').open('x') as f:json.dump(summary,f,indent=2)
    (args.out/'SUCCESS').write_text('Frozen map diagnostic completed.\n')


if __name__=='__main__':main()
