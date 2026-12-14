"""Explicit fresh-Adam/EMA PSD quality fork from saved physical-time EMA models.

This is not exact continuation of the parent runs. All new-fork online weights,
EMA, Adam, scheduler and runtime RNG states are saved every checkpoint interval.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def cpu_tree(value):
    import torch
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def save_state(path,model,ema,optimizer,scheduler,smooth_rng,step,provenance,curve,elapsed):
    import torch
    if path.exists():raise FileExistsError(path)
    payload={'version':1,'model':cpu_tree(model.state_dict()),'ema':cpu_tree(ema.shadow),
             'optimizer':cpu_tree(optimizer.state_dict()),'scheduler':scheduler.state_dict(),
             'torch_cpu_rng':torch.get_rng_state(),'torch_cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
             'smooth_rng':smooth_rng.get_state(),'step':step,'provenance':provenance,
             'curve':curve,'training_seconds':elapsed}
    temporary=path.with_suffix('.tmp')
    torch.save(payload,temporary);temporary.replace(path)
    return payload


def restore_state(path,model,ema,optimizer,scheduler,smooth_rng,provenance):
    import torch
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload['provenance']!=provenance:raise ValueError('Fork checkpoint provenance differs')
    model.load_state_dict(payload['model'])
    current=model.state_dict()
    if payload['ema'].keys()!=current.keys():raise ValueError('EMA state keys differ')
    ema.shadow={k:v.to(device=current[k].device,dtype=current[k].dtype).clone() for k,v in payload['ema'].items()}
    optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
    smooth_rng.set_state(payload['smooth_rng'])
    torch.set_rng_state(payload['torch_cpu_rng'])
    if payload['torch_cuda_rng']:torch.cuda.set_rng_state_all(payload['torch_cuda_rng'])
    return payload


def psd_loss(model,prior,batch,smooth_rng):
    import torch
    x1=prior.sample(batch,noise_generator=smooth_rng)
    tau_diag=torch.rand(batch,device='cuda');tau_d=torch.rand(batch,device='cuda')
    s=torch.rand(batch,device='cuda')*(1-tau_d);t=s+tau_d
    permutation=torch.randperm(batch,device='cuda');n_diag=batch//2;n_boundary=max(1,int(batch*.5/32))
    diag=permutation[:n_diag];boundary=permutation[n_diag:n_diag+n_boundary]
    off=torch.cat([permutation[n_diag+n_boundary:],boundary])
    s[diag],t[diag]=tau_diag[diag],tau_diag[diag];s[boundary],t[boundary]=0.,1.
    u=.5*(s+t)
    x=(1-s[:,None,None])*torch.randn_like(x1)+s[:,None,None]*x1
    prediction=model(x,s,t).float()
    with torch.no_grad():
        diagonal_target=prior.denoiser(x[diag],s[diag]);xo=x[off]
        so,uo,to=(v[off,None,None] for v in (s,u,t))
        d_su=model(xo,s[off],u[off]).float()
        flow_su=(1-uo)/(1-so+1e-8)*xo+(uo-so)/(1-so+1e-8)*d_su
        d_ut=model(flow_su,u[off],t[off]).float()
        weight=(1-to)*(uo-so)/((1-uo)*(to-so)+1e-8)
        off_target=weight*d_su+(1-weight)*d_ut
    return torch.cat([(prediction[diag]-diagonal_target).square().sum(-1),
                      (prediction[off]-off_target).square().sum(-1)]).mean()


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=20261207);p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--checkpoint-every',type=int,default=1000)
    p.add_argument('--couplings',nargs='+',choices=['joint','product'],default=['joint','product'])
    p.add_argument('--resume',action='store_true');p.add_argument('--stop-after-step',type=int,default=0)
    p.add_argument('--max-new-cells',type=int,default=0)
    return p.parse_args()


def main():
    args=parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU PSD fork requires Slurm')
    if min(args.steps,args.checkpoint_every)<=0 or min(args.stop_after_step,args.max_new_cells)<0:raise ValueError('Invalid step limits')
    here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),str(here.parent)]
    import torch
    import toy
    from train_matched import tensor_hash
    from smoothed_prior import SmoothedCategoricalPrior
    from experiment_resume import initialize_run,load_completed_cell,complete_cell,write_final_summary,file_hash
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    parents={coupling:load_completed_cell(args.parent,f'raw_{coupling}_sigma0.25_s0') for coupling in args.couplings}
    if any(p is None or p['args'].get('time_coordinate')!='physical' for p in parents.values()):raise ValueError('Verified physical-time parent required')
    sources=[Path(__file__),here/'toy.py',here/'matched_prior.py',here/'smoothed_prior.py',here/'train_matched.py',
             here/'experiment_resume.py',here.parent/'lens.py',here.parent.parent/'models/dit.py',here.parent.parent/'utils.py']
    scientific={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ['resume','stop_after_step','max_new_cells']}
    hashes={str(p):file_hash(p) for p in sources}
    parent_hashes={coupling:file_hash(args.parent/(p['tag']+'_fmlm.pt')) for coupling,p in parents.items()}
    manifest={'args':scientific,'source_sha256':hashes,'parent_ema_checkpoint_sha256':parent_hashes,
              'policy':'New fresh-Adam/EMA fork, NOT exact parent resume; same physical PSD recipe; shared new seed',
              'codebook':next(iter(parents.values()))['codebook']}
    fresh=initialize_run(args.out,manifest,args.resume)
    if fresh:
        archive=args.out/'sources';archive.mkdir()
        for source in sources:shutil.copyfile(source,archive/source.name)
    manifest_hash=file_hash(args.out/'run_manifest.json');new_cells=0
    summary={'job_id':os.environ['SLURM_JOB_ID'],'manifest_sha256':manifest_hash,'cells':{},'complete':False}
    for coupling,parent in parents.items():
        tag=parent['tag'];completed=load_completed_cell(args.out,tag)
        if completed is not None:summary['cells'][tag]=completed;continue
        if args.max_new_cells and new_cells>=args.max_new_cells:continue
        cfg=argparse.Namespace(**parent['args']);cfg.length=8
        model=toy.make_dit(cfg,16,'fmlm')
        model.load_state_dict(torch.load(args.parent/(tag+'_fmlm.pt'),map_location='cuda',weights_only=True));model.train()
        warmstart_hash=tensor_hash(model)
        opt=torch.optim.Adam(model.parameters(),lr=cfg.lr)
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:min(1.,(step+1)/1000))
        ema=toy.EMA(model,cfg.ema)
        torch.manual_seed(args.seed)
        smooth_rng=torch.Generator(device='cuda').manual_seed(args.seed+50000)
        prior=SmoothedCategoricalPrior(parent['codebook'],16,coupling,.25).torch('cuda')
        states=args.out/'states'/tag;states.mkdir(parents=True,exist_ok=True)
        provenance={'manifest_sha256':manifest_hash,'parent_checkpoint_sha256':parent_hashes[coupling],
                    'tag':tag,'seed':args.seed,'warmstart_tensor_sha256':warmstart_hash}
        pointer=states/'latest.json';start=0;curve=[];previous_seconds=0.
        if pointer.exists():
            if not args.resume:raise ValueError('Existing fork state requires explicit --resume')
            record=json.loads(pointer.read_text());path=states/record['file']
            if file_hash(path)!=record['sha256']:raise ValueError('Fork checkpoint hash differs')
            restored=restore_state(path,model,ema,opt,scheduler,smooth_rng,provenance)
            start=restored['step'];curve=restored['curve'];previous_seconds=restored['training_seconds']
            print(f'{tag}: EXACT new-fork state restored at step{start}',flush=True)
        elif any(states.iterdir()):raise ValueError('Unindexed fork state exists; inspect rather than discard')
        def checkpoint(step,elapsed):
            path=states/f'step_{step:06d}.pt'
            save_state(path,model,ema,opt,scheduler,smooth_rng,step,provenance,curve,elapsed)
            temporary=states/'latest.tmp'
            temporary.write_text(json.dumps({'file':path.name,'sha256':file_hash(path),'step':step}));temporary.replace(pointer)
        if not pointer.exists():checkpoint(0,0.)
        started=time.monotonic()
        for step in range(start+1,args.steps+1):
            loss=psd_loss(model,prior,cfg.batch_size,smooth_rng)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite PSD loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();scheduler.step();ema.update(model)
            stop=args.stop_after_step and step>=args.stop_after_step
            if step%args.checkpoint_every==0 or step==args.steps or stop:
                torch.cuda.synchronize();elapsed=previous_seconds+time.monotonic()-started
                row={'step':step,'loss':float(loss.detach()),'training_seconds':elapsed};curve.append(row)
                checkpoint(step,elapsed);print(tag,json.dumps(row),flush=True)
            if stop and step<args.steps:
                print('Execution stop after saved full state; no cell declared complete.',flush=True);return
        training_seconds=previous_seconds+time.monotonic()-started
        # Final publication checkpoint is EMA; raw online state remains in states/.
        ema.copy_to(model);model.eval()
        torch.save(model.state_dict(),args.out/(tag+'_fmlm.pt'))
        shutil.copyfile(args.parent/(tag+'_flm.pt'),args.out/(tag+'_flm.pt'))
        result={**parent,'job_id':os.environ['SLURM_JOB_ID'],'fmlm_initial_sha256':warmstart_hash,
                'fmlm_seconds':training_seconds,'flm_reused_from_parent':True,
                'fork':{'args':scientific,'manifest_sha256':manifest_hash,'parent_checkpoint_sha256':parent_hashes[coupling],
                        'new_optimizer':True,'new_ema':True,'exact_parent_resume':False,
                        'full_state_saved_every':args.checkpoint_every,'final_state_pointer':str(pointer),
                        'curve':curve,'steps':args.steps}}
        # Parent endpoint metrics must not masquerade as measurements of the fork.
        for key in list(result):
            if key.startswith(('endpoint_','decoded_','exact_flow_','raw_readout_','ode_')) or key in ('native_final_max_error','validity_note'):
                result.pop(key)
        with (args.out/(tag+'.json')).open('x') as f:json.dump(result,f,indent=2)
        complete_cell(args.out,tag,result,[args.out/(tag+suffix) for suffix in ['_flm.pt','_fmlm.pt','.json']])
        summary['cells'][tag]=result;new_cells+=1
        del model,opt,ema,scheduler
    summary['complete']=len(summary['cells'])==len(parents)
    write_final_summary(args.out,summary)
    if summary['complete']:(args.out/'SUCCESS').write_text('Paired PSD quality fork completed; quality evaluated separately.\n')


if __name__=='__main__':main()
