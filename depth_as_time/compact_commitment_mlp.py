"""Fit a compact private MLP in a trained one-step FMLM; load a standalone export."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from depth_as_time.collect_referee_control import BASE, MODELS
from depth_as_time.commitment_trained_transfer import endpoint, load_candidates
from depth_as_time.component_share import FoldedAdaLN, task_condition
from depth_as_time.eval_joint_mlp_donors_cpu import load_native, make_native
from depth_as_time.recompress_width_cpu import fit as fit_pruned

OUT = BASE/'results/commitment_policy/compact_mlp'
FAMILIES = ('affine','shared_residual','pruned_gelu')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path, data):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


class CompactSlot(nn.Module):
    def __init__(self, dim, width, family, shared):
        super().__init__()
        middle = nn.GELU(approximate='tanh') if family=='pruned_gelu' else nn.Identity()
        self.local = nn.Sequential(nn.Linear(dim,width),middle,nn.Linear(width,dim))
        self.shared = shared if family=='shared_residual' else None

    def forward(self,x):
        local=self.local(x)
        return local if self.shared is None else self.shared(x)+local


@contextmanager
def use_slot(model,slot,replacement):
    old=model.blocks[slot].mlp
    try:
        model.blocks[slot].mlp=replacement
        yield
    finally:
        model.blocks[slot].mlp=old


def export(model, config, slot, donor, width, family, dest, source_hash):
    params=dict(model.named_parameters())
    buffers=dict(model.named_buffers())
    state={k:v.detach().contiguous() for k,v in {**params,**buffers}.items()}
    desc={'format':'commitment-compact-v1','config':config,'slot':slot,'donor':donor,'width':width,
          'family':family,'source_checkpoint_sha256':source_hash,'query':[0,1],'parameters':sum(v.numel() for v in params.values()),
          'buffers':sum(v.numel() for v in buffers.values())}
    tmp=dest.with_suffix('.partial')
    save_file(state,str(tmp),metadata={'architecture':json.dumps(desc)})
    tmp.replace(dest)
    return desc


def load_export(path):
    """Construct a native CPU DIT architecture and load all weights from one file."""
    with safe_open(str(path),framework='pt',device='cpu') as file:
        desc=json.loads(file.metadata()['architecture'])
        if desc['format']!='commitment-compact-v1' or desc['family'] not in FAMILIES:
            raise ValueError('Unsupported compact FMLM layout')
        model=make_native(desc['config'])
        donor=model.blocks[desc['donor']]
        dim=donor.norm1.weight.numel()
        with torch.device('meta'):
            compact=CompactSlot(dim,desc['width'],desc['family'],donor.mlp)
            for i,b in enumerate(model.blocks):
                b.attn_qkv=donor.attn_qkv
                b.attn_out=donor.attn_out
                b.mlp=compact if i==desc['slot'] else donor.mlp
                b.adaLN_modulation=FoldedAdaLN(torch.empty(6*dim))
        params=dict(model.named_parameters())
        buffers=dict(model.named_buffers())
        canonical={id(v):k for k,v in {**params,**buffers}.items()}
        aliases={**dict(model.named_parameters(remove_duplicate=False)),**dict(model.named_buffers(remove_duplicate=False))}
        if set(file.keys())!=set(canonical.values()):
            raise ValueError('Export tensors do not match the declared architecture')
        tensors={k:file.get_tensor(k) for k in file.keys()}
        model.load_state_dict({k:tensors[canonical[id(v)]] for k,v in aliases.items()},strict=True,assign=True)
    assert sum(v.numel() for v in model.parameters())==desc['parameters']
    return model.eval().requires_grad_(False),desc


def capture(model,slot,donor,seed,n):
    result={k:[] for k in ('input','activated','private','shared')}
    private=model.blocks[slot].mlp
    shared=model.blocks[donor].mlp
    def output_hook(_module,args,out):
        result['input'].append(args[0].flatten(0,1).detach().clone())
        result['private'].append(out.flatten(0,1).detach().clone())
        result['shared'].append(shared(args[0]).flatten(0,1).detach().clone())
    def hidden_hook(_module,_args,out):
        result['activated'].append(out.flatten(0,1).detach().clone())
    h=private.register_forward_hook(output_hook)
    g=private[1].register_forward_hook(hidden_hook)
    rng=torch.Generator().manual_seed(seed)
    c=task_condition(model)
    try:
        for _ in range(n):
            z=torch.randn(1,model.config.model.length,model.vocab_size,generator=rng)
            x=model.vocab_embed(z)
            rot=model.rotary_emb(x)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                for block in model.blocks[:slot+1]:
                    x=block(x,rot,c=c,use_jvp_attn=True)
    finally:
        h.remove();g.remove()
    assert all(len(v)==n for v in result.values())
    return {k:torch.cat(v).float() for k,v in result.items()}


def fit_maps(data,model,slot,donor,widths):
    x=data['input'].double()
    mean=x.mean(0);x=x-mean
    gram=x.T@x
    ridge=0.001*gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    chol=torch.linalg.cholesky(gram)
    dim=x.shape[1]
    shared=model.blocks[donor].mlp
    private=model.blocks[slot].mlp
    maps={}
    for family in ('affine','shared_residual'):
        y=data['private'].double()
        if family=='shared_residual':
            y-=data['shared']
        target_mean=y.mean(0)
        cross=x.T@(y-target_mean)
        standardized=torch.linalg.solve_triangular(chol,cross,upper=False)
        u,s,vh=torch.linalg.svd(standardized,full_matrices=False)
        for width in widths:
            m=CompactSlot(dim,width,family,shared)
            root=s[:width].sqrt()
            up=torch.linalg.solve_triangular(chol.T,u[:,:width]*root,upper=True).T
            down=(root[:,None]*vh[:width]).T
            m.local[0].weight.copy_(up);m.local[0].bias.copy_(-up@mean)
            m.local[2].weight.copy_(down);m.local[2].bias.copy_(target_mean)
            maps[f'{family}_{width}']=m
    prefix=f'blocks.{slot}.mlp.'
    state={prefix+k:v for k,v in private.state_dict().items()}
    for width in widths:
        fitted=fit_pruned(data['activated'],state,slot,width)
        m=CompactSlot(dim,width,'pruned_gelu',shared)
        m.local.load_state_dict({k.removeprefix(prefix):v for k,v in fitted.items()})
        maps[f'pruned_gelu_{width}']=m
    return maps,float(ridge)


def energy(x):
    return float(x.double().square().sum())


def validate(maps,data):
    target=data['private']
    shared_loss=energy(data['shared']-target)
    target_energy=energy(target)
    scores={}
    for label,m in maps.items():
        with torch.autocast('cpu',dtype=torch.bfloat16):
            pred=m(data['input'])
        loss=energy(pred.float()-target)
        scores[label]={'sse':loss,'relative_squared_error':loss/target_energy,'relative_to_retie':loss/shared_loss}
    return scores


@torch.inference_mode()
def experiment(ds):
    directory=OUT/ds;directory.mkdir(parents=True,exist_ok=True)
    peak,donor=(6,5) if ds=='LM1B' else (4,3)
    slots=[peak,peak+1,0]
    folder=MODELS/('FMLM-B-'+ds)
    original=load_native(folder)
    config=json.loads((folder/'config.json').read_text())
    models,sources=load_candidates(original,ds,peak,donor,slots=slots)
    length=original.config.model.length
    fit_n,val_n=8192//length,2048//length
    archive=BASE/'results/referee_development'/('LM1B_fresh128_cpu_61453.npz' if ds=='LM1B' else 'OWT_fresh128_cpu_assembled.npz')
    controls=BASE/'results/commitment_exchange'/(ds+'_trained.npz')
    control_meta=json.loads(controls.with_name(ds+'_trained_sources.json').read_text())
    assert digest(archive)==control_meta['reference_sha256']
    assert all(sources[str(slot)]['sha256']==control_meta['models'][str(slot)]['sha256'] for slot in slots)
    models_for_slot={};local_scores={};sizes={};ridge={}
    for slot in slots:
        model=models[slot]
        calib=capture(model,slot,donor,61881,fit_n)
        val=capture(model,slot,donor,61882,val_n)
        fits,ridge[slot]=fit_maps(calib,model,slot,donor,[64] if slot==0 else [64,256])
        del calib
        local_scores[slot]=validate(fits,val)
        del val
        models_for_slot[slot]=fits
        sizes[slot]={}
        for label,m in fits.items():
            with use_slot(model,slot,m):
                sizes[slot][label]=sum(p.numel() for p in model.parameters())
        with use_slot(model,slot,model.blocks[donor].mlp):
            sizes[slot]['retied']=sum(p.numel() for p in model.parameters())
        sizes[slot]['full']=sum(p.numel() for p in model.parameters())
        for label,sz in sizes[slot].items():
            if label not in ('retied','full'):
                width=int(label.rsplit('_',1)[1]);dim=model.blocks[slot].norm1.weight.numel()
                assert sz==sizes[slot]['retied']+(2*dim+1)*width+dim
        print(ds,slot,'local validation',{k:round(v['relative_to_retie'],4) for k,v in local_scores[slot].items()},flush=True)
    best=min((k for k in models_for_slot[peak] if k.endswith('_64')),key=lambda k:local_scores[peak][k]['sse'])
    family=best.rsplit('_',1)[0]
    artifact=directory/'compact64.safetensors'
    with use_slot(models[peak],peak,models_for_slot[peak][best]):
        desc=export(models[peak],config,peak,donor,64,family,artifact,sources[str(peak)]['sha256'])
    successor=peak+1
    successor_path=directory/'compact64_successor.safetensors'
    with use_slot(models[successor],successor,models_for_slot[successor][best]):
        export(models[successor],config,successor,donor,64,family,successor_path,sources[str(successor)]['sha256'])
    successor_loaded,_=load_export(successor_path)
    deployed,desc_reloaded=load_export(artifact)
    assert desc==desc_reloaded
    write(directory/'fit.json',{'dataset':ds,'fit_seed':61881,'fit_sequences':fit_n,'val_seed':61882,'val_sequences':val_n,
        'raw_parameters':sizes,'checkpoint_sources':sources,'input_ridge':ridge,'local_validation':local_scores,
        'chosen_before_endpoint':best,'artifact_sha256':digest(artifact),'artifact_bytes':artifact.stat().st_size,
        'successor_sha256':digest(successor_path),'successor_bytes':successor_path.stat().st_size,
        'export':desc,'protocol_sha256':digest(OUT/'PROTOCOL.md'),'script_sha256':digest(__file__)})
    print(ds,'exported',best,desc['parameters'],flush=True)
    with np.load(archive) as data, np.load(controls) as prior:
        assert int(data['seed'])==61453 and int(data['cross_steps'][-1])==127
        native,solver=data['s_tokens'][:,-1],data['t_tokens'][:,-1]
        np.testing.assert_array_equal(native,prior['native']);np.testing.assert_array_equal(solver,prior['teacher'])
        fixed={f'{slot}_{arm}':prior[f'{slot}_{arm}'] for slot in slots for arm in ('full','retied')}
    rng=torch.Generator().manual_seed(61453)
    prefix=32 if ds=='LM1B' else 12
    c=task_condition(original);records={}
    for i in range(len(native)):
        noise=torch.randn(1,length,original.vocab_size,generator=rng)
        start=original.vocab_embed(noise);rot=original.rotary_emb(start)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            np.testing.assert_array_equal(endpoint(original,start,rot,c),native[i])
            for slot in slots:
                mdl=models[slot]
                state=start
                for block in mdl.blocks[:slot]:
                    state=block(state,rot,c=c,use_jvp_attn=True)
                # Historical controls are available on every identical input. Check all
                # scored control outputs directly to keep counterfactuals paired.
                for arm,mod in [('full',mdl.blocks[slot].mlp),('retied',mdl.blocks[donor].mlp)]:
                    with use_slot(mdl,slot,mod):
                        got=endpoint(mdl,state,rot,c,slot)
                    np.testing.assert_array_equal(got,fixed[f'{slot}_{arm}'][i])
                for label,substitute in models_for_slot[slot].items():
                    if i>=prefix and label!=best:
                        continue
                    if slot==peak and label==best:
                        got=endpoint(deployed,start,rot,c)
                        if i<2:
                            with use_slot(mdl,slot,substitute):
                                np.testing.assert_array_equal(got,endpoint(mdl,state,rot,c,slot))
                    else:
                        with use_slot(mdl,slot,substitute):
                            got=endpoint(mdl,state,rot,c,slot)
                        if i<2 and slot==successor and label==best:
                            np.testing.assert_array_equal(got,endpoint(successor_loaded,start,rot,c))
                    records.setdefault(f'{slot}_{label}',[]).append(got)
        if (i+1)%8==0 or i+1==prefix:
            print(ds,'evaluated',i+1,'of',len(native),flush=True)
        if i+1==prefix:
            summarize(directory,dict(native=native[:prefix],solver=solver[:prefix],**{k:v[:prefix] for k,v in fixed.items()},
                                     **{k:np.stack(v) for k,v in records.items()}),slots,prefix,best,early=True)
    arrays=dict(native=native,solver=solver,**fixed,**{k:np.stack(v) for k,v in records.items()})
    np.savez_compressed(directory/'tokens.npz',**arrays)
    summarize(directory,arrays,slots,prefix,best,early=False)


def interval(seq,indices):
    return {'mean':float(seq.mean()),'paired_sequence_ci95':np.quantile(seq[indices].mean(1),[.025,.975]).tolist()}


def evaluate_arrays(arrays,slots,selection,begin,end):
    rng=np.random.default_rng(61883)
    boot=rng.integers(end-begin,size=(4000,end-begin))
    results={}
    keys=[k for k,v in arrays.items() if k not in ('native','solver') and len(v)>=end]
    for ref in ['native','solver']:
        truth=arrays[ref][begin:end]
        scores={k:(arrays[k][begin:end]==truth).mean(1) for k in keys}
        arms={}
        for k,s in scores.items():
            slot=k.split('_',1)[0]
            full=scores[slot+'_full'];tied=scores[slot+'_retied']
            delta=full-tied;restored=s-tied
            denom=delta[boot].mean(1)
            entry={'agreement':interval(s,boot),'gain_over_retied_pp':interval(100*restored,boot),
                   'difference_from_full_pp':interval(100*(s-full),boot)}
            if abs(delta.mean())>1e-8:
                entry['fraction_of_full_minus_retied']=float(restored.mean()/delta.mean())
            if (denom>0).all():
                entry['fraction_paired_bootstrap_ci95']=np.quantile(restored[boot].mean(1)/denom,[.025,.975]).tolist()
            arms[k]=entry
        across={}
        labels=[k.split('_',1)[1] for k in scores if k.startswith(str(slots[0])+'_')]
        for label in labels:
            for other in slots[1:]:
                target=f'{other}_{label}'
                if target in scores:
                    across[f'{slots[0]}_minus_{other}_{label}_pp']=interval(100*(scores[f'{slots[0]}_{label}']-scores[target]),boot)
        for slot in slots:
            for width in (64,256):
                for left,right in [('pruned_gelu','affine'),('pruned_gelu','shared_residual'),('affine','shared_residual')]:
                    a,b=f'{slot}_{left}_{width}',f'{slot}_{right}_{width}'
                    if a in scores and b in scores:
                        across[f'{a}_minus_{b}_pp']=interval(100*(scores[a]-scores[b]),boot)
        results[ref]={'arms':arms,'paired_differences':across}
    return {'indices':[begin,end],'sequences':end-begin,'metrics':results}


def summarize(directory,arrays,slots,split,best,early):
    result={'selected':best,'screen':evaluate_arrays(arrays,slots,best,0,split)}
    if not early:
        n=len(arrays['native'])
        result['confirmation']=evaluate_arrays(arrays,slots,best,split,n)
        result['combined']=evaluate_arrays(arrays,slots,best,0,n)
        result['tokens_sha256']=digest(directory/'tokens.npz')
    write(directory/('screen.json' if early else 'results.json'),result)


@torch.inference_mode()
def sample(args):
    model,_=load_export(args.model)
    c=task_condition(model)
    rng=torch.Generator().manual_seed(args.seed)
    ids=[]
    for _ in range(args.n):
        z=torch.randn(1,model.config.model.length,model.vocab_size,generator=rng)
        x=model.vocab_embed(z);rot=model.rotary_emb(x)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            ids.append(endpoint(model,x,rot,c))
    with args.out.open('xb') as stream:
        np.savez_compressed(stream,tokens=np.stack(ids),seed=args.seed)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest='action',required=True)
    fit=actions.add_parser('fit')
    fit.add_argument('dataset',choices=['LM1B','OWT'])
    generate=actions.add_parser('sample')
    generate.add_argument('model',type=Path);generate.add_argument('--out',type=Path,required=True)
    generate.add_argument('--n',type=int,default=1);generate.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    threads=min(2,len(os.sched_getaffinity(0)))
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    if args.action=='fit':
        experiment(args.dataset)
    else:
        if args.n<1:
            parser.error('--n must be positive')
        sample(args)


if __name__=='__main__':
    main()
