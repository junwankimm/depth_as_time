"""Exact native-loop continuation and fixed extra-traversal evaluation helpers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from depth_as_time.loop_quality import ROOT,digest,flow_update,write
from depth_as_time import component_share as cs

PARENT=ROOT/'depth_as_time/results/loop_quality_20261106/native_pair_low_lr_v1'


def source_hashes():
    return {str(p):digest(p) for p in [Path(__file__),Path(cs.__file__),
        ROOT/'depth_as_time/loop_quality.py',ROOT/'depth_as_time/lens.py',
        ROOT/'models/dit.py',ROOT/'utils.py',PARENT/'native_loop_quality.py']}


def route_counts(extra):
    if type(extra) is not int or extra not in (0,1,2):raise ValueError('Fixed extra counts0/1/2 only')
    return list(range(6))+list(range(2,6))*extra+list(range(6,12))


class Model(cs.ComponentShared):
    def __init__(self,teacher,loop):
        super().__init__(teacher,'untied_folded',fold_batch_size=8)
        self.loop=loop;self.extra=1 if loop else 0;self.capture=False;self.relative_updates=[]
        if loop:self.repeat_gate=cs.torch.nn.Parameter(cs.torch.zeros((),device=next(teacher.parameters()).device))
    def forward(self,z):
        t=cs.torch;m=self.backbone;self.relative_updates=[]
        with t.autocast('cuda',enabled=False):
            h=m.vocab_embed(z);c=cs.task_condition(m,len(z));rotary=m.rotary_emb(h)
        with t.autocast('cuda',dtype=t.bfloat16):
            for idx,b in enumerate(m.blocks):
                h=b(h,rotary,c=c,seqlens=None)
                if self.loop and idx==5:
                    for _ in range(self.extra):
                        original=h
                        for j in range(2,6):h=m.blocks[j](h,rotary,c=c,seqlens=None)
                        delta=self.repeat_gate.tanh()*(h-original)
                        if self.capture:self.relative_updates.append((delta.detach().float().norm(dim=-1)/original.detach().float().norm(dim=-1).clamp_min(1e-12)).cpu())
                        h=original+delta
            logits=m.output_layer(h,c=c).float()
        return (30.*t.tanh(logits/30.)).log_softmax(-1)


def target_function(teacher):
    from depth_as_time import lens
    t=cs.torch
    schedule=lens.fmlm_step_times(lens.TimeLUT(teacher.vocab_size),2)
    schedule=[(s,u,t.tensor(ts,device='cuda'),t.tensor(tu,device='cuda')) for s,u,ts,tu,_ in schedule]
    @t.no_grad()
    def target(z):
        x=z
        for i,(s,u,ts,tu) in enumerate(schedule):
            lp=lens.model_logprobs(teacher,x,s,u)
            if i==1:return lp
            x=flow_update(x,lp.exp(),ts,tu)
    return target


def restore(teacher,path,fast=False):
    from depth_as_time import refine_component_ema as R
    t=cs.torch;ck=t.load(path,map_location='cpu',weights_only=False)
    original=ck['metadata'].get('parent_metadata',ck['metadata'])
    if original['lr']!=1e-5 or original['arm'] not in ['base','pre'] or original['seed']!=20261106:
        raise ValueError('Wrong parent recipe')
    for p,h in original['source_sha256'].items():
        if Path(p).name in ('model.safetensors','config.json') and digest(p)!=h:
            raise ValueError('Frozen pretrained boundary weights/config changed')
    loop=original['arm']=='pre';model=Model(teacher,loop).eval()
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    if params.keys()!=ck['trainable'].keys():raise ValueError('State schema mismatch')
    with t.no_grad():
        for n,p in params.items():p.copy_(ck['trainable'][n])
    already_fast=ck['metadata'].get('gate_lr')==1e-3
    if already_fast:
        opt=t.optim.Adam([{'params':[p for n,p in params.items() if n!='repeat_gate'],'lr':1e-5},
                          {'params':[model.repeat_gate],'lr':1e-3}],lr=1e-5)
    else:opt=t.optim.Adam(list(params.values()),lr=1e-5)
    opt.load_state_dict(ck['optimizer'])
    gen=t.Generator(device='cuda');gen.set_state(ck['generator'])
    R.assert_exact(R.trainable_state(model),ck['trainable'])
    R.assert_exact(opt.state_dict(),ck['optimizer']);R.assert_exact(gen.get_state(),ck['generator'])
    if fast and not already_fast:
        if not loop:raise ValueError('Fast gate needs loop')
        before={p:{k:(v.clone() if t.is_tensor(v) else v) for k,v in s.items()} for p,s in opt.state.items()}
        opt.param_groups[0]['params']=[p for p in opt.param_groups[0]['params'] if p is not model.repeat_gate]
        opt.add_param_group({'params':[model.repeat_gate],'lr':1e-3})
        for p,s in before.items():R.assert_exact(s,opt.state[p])
    if already_fast and not fast:raise ValueError('Refusing to change resumed scalar LR')
    return model,opt,gen,ck


def check_old(model,target):
    import numpy as np
    t=cs.torch;name='trained_pre' if model.loop else 'trained_base'
    with np.load(PARENT/f'evaluation_{name}.npz') as d:ys=d['student_tokens'].copy();yt=d['teacher_tokens'].copy()
    g=t.Generator(device='cuda').manual_seed(202611061)
    actual=[];refs=[]
    with t.no_grad():
        for _ in range(len(ys)//8):
            z=t.randn(8,128,30522,device='cuda',generator=g)
            actual.append(model(z).argmax(-1).cpu());refs.append(target(z).argmax(-1).cpu())
    np.testing.assert_array_equal(t.cat(actual).numpy(),ys);np.testing.assert_array_equal(t.cat(refs).numpy(),yt)


def check_historical_forward(model,target):
    """Execute the archived method itself, with identical weights and input."""
    import ast
    from depth_as_time import refine_component_ema as R
    t=cs.torch;path=PARENT/'native_loop_quality.py';tree=ast.parse(path.read_text())
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='Model')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    namespace={'torch':t,'cs':cs}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
    gen=t.Generator(device='cuda').manual_seed(202611082)
    z=t.randn(8,128,30522,device='cuda',generator=gen);ref=target(z)
    params=[p for p in model.parameters() if p.requires_grad]
    old=namespace['forward'](model,z);loss=(ref.exp()*(ref-old)).sum(-1).mean()
    old_grads=[g.detach().clone() for g in t.autograd.grad(loss,params)]
    new=model(z);R.assert_exact(old.detach(),new.detach())
    loss=(ref.exp()*(ref-new)).sum(-1).mean()
    R.assert_exact(old_grads,list(t.autograd.grad(loss,params)))


def step(model,opt,gen,target):
    t=cs.torch;z=t.randn(8,128,30522,device='cuda',generator=gen)
    ref=target(z);opt.zero_grad(set_to_none=True);got=model(z)
    loss=(ref.exp()*(ref-got)).sum(-1).mean()
    if not t.isfinite(loss):raise FloatingPointError('Nonfinite KL')
    loss.backward();norm=t.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
    if not t.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
    opt.step()
    return dict(kl=float(loss.detach()),norm=float(norm),gate=float(model.repeat_gate.tanh().detach()) if model.loop else None)


def smoke(a,teacher,target):
    import numpy as np
    from depth_as_time import refine_component_ema as R
    t=cs.torch;gates={}
    for arm in ['base','pre']:
        model,opt,gen,ck=restore(teacher,PARENT/arm/'last.pt');check_old(model,target)
        check_historical_forward(model,target)
        calls=[];handles=[b.register_forward_hook(lambda m,i,o,j=j:calls.append(j)) for j,b in enumerate(model.backbone.blocks)]
        if arm=='pre':
            for extra in [0,1,2]:
                calls.clear();model.extra=extra
                with t.no_grad():model(t.randn(8,128,30522,device='cuda'))
                assert calls==route_counts(extra)
            model.extra=1
        for h in handles:h.remove()
        # Actual parent optimizer/RNG continuation, with an intervening disk restore.
        losses=[]
        for _ in range(4):losses.append(step(model,opt,gen,target))
        full_state=R.trainable_state(model);full_opt=opt.state_dict();full_rng=gen.get_state().clone()
        del model,opt,gen
        model,opt,gen,ck=restore(teacher,PARENT/arm/'last.pt')
        split=[]
        for _ in range(2):split.append(step(model,opt,gen,target))
        path=a.out/f'{arm}_resume_fixture.pt'
        cs.save_checkpoint(path,model,opt,gen,2002,[],ck['metadata'])
        del model,opt,gen
        model,opt,gen,_=restore(teacher,path)
        for _ in range(2):split.append(step(model,opt,gen,target))
        R.assert_exact(full_state,R.trainable_state(model));R.assert_exact(full_opt,opt.state_dict());R.assert_exact(full_rng,gen.get_state());R.assert_exact(losses,split)
        gates[arm]={'historical256_tokens_exact':True,'archived_forward_logprobs_and_gradients_exact':True,
                    'weights_adam_rng_exact_restore':True,'four_vs_two_plus_two_exact':True}
        del model,opt,gen,full_state,full_opt
    model,opt,gen,ck=restore(teacher,PARENT/'pre/last.pt');model.capture=True
    gen.manual_seed(202611081);grads=[];ratios=[];losses=[]
    for _ in range(32):
        z=t.randn(8,128,30522,device='cuda',generator=gen);ref=target(z);got=model(z)
        loss=(ref.exp()*(ref-got)).sum(-1).mean()
        grads.append(float(t.autograd.grad(loss,model.repeat_gate)[0]));ratios.append(model.relative_updates[0].numpy());losses.append(float(loss.detach()))
    grads=np.asarray(grads);indices=np.random.default_rng(202611081).integers(0,len(grads),(5000,len(grads)))
    ci=np.quantile(grads[indices].mean(1),[.025,.975]).tolist()
    result=dict(gates=gates,raw_gate_gradient_batches=grads.tolist(),gradient_mean=float(grads.mean()),gradient_ci95=ci,
         optional_fast_gate_qualified=bool(ci[1]<0),effective_gate=float(model.repeat_gate.tanh().detach()),
         token_relative_update_quantiles=np.quantile(np.concatenate(ratios),[.1,.5,.9,.99]).tolist(),
         scope='32 fresh B8 batches; bootstrap independent batches conditional on checkpoint. Relative norm is tokenwise, not global energy or semantic information.')
    result.update(parent_sha256={arm:digest(PARENT/arm/'last.pt') for arm in ['base','pre']},
                  source_sha256=digest(__file__),source_manifest=source_hashes(),
                  job_id=os.environ['SLURM_JOB_ID'],gpu=t.cuda.get_device_name(),torch=t.__version__)
    write(a.out/'smoke.json',result);print(json.dumps(result),flush=True)


def train(a,teacher,target):
    from depth_as_time import refine_component_ema as R
    t=cs.torch;arm='base' if a.arm=='base' else 'pre';fast=a.arm=='pre_fast'
    if fast:
        diagnostic=json.loads(a.diagnostic.read_text())
        if not diagnostic['optional_fast_gate_qualified']:raise ValueError('Predeclared fast-gate criterion not met')
        if diagnostic['parent_sha256']['pre']!=digest(PARENT/'pre/last.pt') or diagnostic['source_manifest']!=source_hashes():
            raise ValueError('Diagnostic does not match fork checkpoint/source')
    path=a.out/'last.pt' if a.resume else PARENT/arm/'last.pt'
    model,opt,gen,ck=restore(teacher,path,fast)
    if not a.resume:check_old(model,target)
    metadata=ck['metadata'] if a.resume else dict(parent_metadata=ck['metadata'],parent_sha256=digest(path),arm=a.arm,
        gate_lr=1e-3 if fast else 1e-5,objective='unchanged FMLM2 endpointKL',planned_final=10000,
        source_sha256=source_hashes(),diagnostic_sha256=digest(a.diagnostic) if fast else None)
    for p,h in metadata['source_sha256'].items():
        if digest(p)!=h:raise ValueError('Training source changed')
    start=ck['step'];curve=ck['curve'];begin=time.monotonic()
    if start>=10000:raise ValueError('Already complete')
    write(a.out/'metadata.json',metadata)
    for i in range(start+1,10001):
        row=step(model,opt,gen,target);row.update(step=i,continuation_seconds=time.monotonic()-begin);curve.append(row)
        if i%500==0:print(a.arm,row,flush=True)
        if i%1000==0:
            cs.save_checkpoint(a.out/'last.pt',model,opt,gen,i,curve,metadata);write(a.out/'curve.json',curve)
            if i in [5000,10000]:os.link(a.out/'last.pt',a.out/f'checkpoint_step{i}.pt')
    for p,h in metadata['source_sha256'].items():assert digest(p)==h
    assert digest(PARENT/arm/'last.pt')==metadata['parent_sha256']
    write(a.out/'completion.json',dict(step=10000,seconds=time.monotonic()-begin,checkpoint_sha256=digest(a.out/'last.pt'),
         generator_sha256=hashlib.sha256(gen.get_state().cpu().numpy().tobytes()).hexdigest(),gate=curve[-1]['gate'],source_and_parent_unchanged=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['smoke','train'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=['base','pre','pre_fast']);p.add_argument('--resume',action='store_true')
    p.add_argument('--diagnostic',type=Path);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    a.out.mkdir(parents=True,exist_ok=a.resume)
    if not a.resume:shutil.copy2(__file__,a.out/Path(__file__).name)
    from depth_as_time import lens
    teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False);target=target_function(teacher)
    (smoke if a.command=='smoke' else train)(a,teacher,target)


if __name__=='__main__':main()
