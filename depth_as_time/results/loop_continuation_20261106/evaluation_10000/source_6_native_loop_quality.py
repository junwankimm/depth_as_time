"""Native-capacity, identity-initialized pre-transition recurrence follow-up.

The repeat gate is tanh(raw), initially zero. Negative learned gates mean signed
residual correction, not an additional forward-time step. No gate grid/search.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
from depth_as_time.loop_quality import digest, flow_update, write, ROOT


def pre_route():
    return list(range(6))+list(range(2,6))+list(range(6,12))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--lr',type=float,choices=[1e-4,1e-5],default=1e-4)
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm required')
    import numpy as np
    import torch
    from depth_as_time import lens,component_share as cs
    torch.manual_seed(20261106)
    a.out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    old=ROOT/'depth_as_time/results/loop_quality_20261106/pilot_v1'
    sources=[Path(__file__),ROOT/'depth_as_time/loop_quality.py',Path(cs.__file__),Path(lens.__file__),ROOT/'models/dit.py',
             ROOT/'depth_as_time/audit_generation_quality.py']
    weights=Path(lens.CKPT_DIR)/'FMLM-B-LM1B'
    hashes={str(x):digest(x) for x in sources+[weights/'model.safetensors',weights/'config.json',old/'evaluation_original_1step.npz']}
    for src in sources:shutil.copy2(src,a.out/src.name)
    protocol=dict(kind='native-capacity identity-initialized recurrence',route=pre_route(),gate='tanh(raw), raw initialized0; signed gate, report final value',
                  updates=2000,lr=a.lr,optimizer='reset Adam, all blocks plus scalar gate; frozen boundaries',seed=20261106,
                  evaluation_seed=202611061,n=256,batch_size=8,objective='endpointKL to original2step gamma0, no hidden hints',
                  origin='original FMLM, fixed-task AdaLN folded with exact function gate; no compressed checkpoint',
                  rationale='Previous16-call compressed routes did not exceed the unadapted compressed baseline. Preserve native6 and11 once and remove initial-function damage with a zero gate. Two arms only, no selection of a best checkpoint.',
                  learning_rate_sensitivity=('Primary native pair' if a.lr==1e-4 else 'Fixed1e-5 sensitivity after BOTH1e-4 arms failed to improve original quality and had worse held-out targetKL. Same2000updates/noise/initialization; retain both outcomes, no LR grid or checkpoint selection.'),
                  limitations='Signed gate is a generic residual adaptation; a negative learned value is not forward-time recurrence. Equal updates, not equal training FLOPs. One seed and short adaptation.',
                  source_sha256=hashes,job_id=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    write(a.out/'protocol.json',protocol)
    teacher=lens.load_backbone('FMLM-B-LM1B','cuda').eval().requires_grad_(False)
    schedule=lens.fmlm_step_times(lens.TimeLUT(teacher.vocab_size),2)
    schedule=[(s,t,torch.tensor(ts,device='cuda'),torch.tensor(tt,device='cuda')) for s,t,ts,tt,_ in schedule]
    @torch.no_grad()
    def target(z):
        x=z
        for i,(s,t,ts,tt) in enumerate(schedule):
            lp=lens.model_logprobs(teacher,x,s,t)
            if i==1:return lp
            x=flow_update(x,lp.exp(),ts,tt)

    class Model(cs.ComponentShared):
        def __init__(self,loop):
            super().__init__(teacher,'untied_folded',fold_batch_size=8)
            self.loop=loop
            if loop:self.repeat_gate=torch.nn.Parameter(torch.zeros((),device='cuda'))
        def forward(self,z):
            m=self.backbone
            with torch.autocast('cuda',enabled=False):
                h=m.vocab_embed(z);c=cs.task_condition(m,len(z));rotary=m.rotary_emb(h)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for idx,b in enumerate(m.blocks):
                    h=b(h,rotary,c=c,seqlens=None)
                    if self.loop and idx==5:
                        original=h
                        for j in range(2,6):h=m.blocks[j](h,rotary,c=c,seqlens=None)
                        h=original+self.repeat_gate.tanh()*(h-original)
                logits=m.output_layer(h,c=c).float()
            return (30.*torch.tanh(logits/30.)).log_softmax(-1)

    z=torch.randn(8,128,teacher.vocab_size,device='cuda')
    models={name:Model(loop).eval() for name,loop in [('base',False),('pre',True)]}
    with torch.no_grad():
        native=lens.model_logprobs(teacher,z,0.,1.)
        assert torch.equal(models['base'](z),native)
        assert torch.equal(models['pre'](z),native)
        bp=dict(models['base'].named_parameters());lp=dict(models['pre'].named_parameters())
        assert lp.keys()-bp.keys()=={'repeat_gate'}
        assert all(torch.equal(p,lp[n]) for n,p in bp.items())
    loop=models['pre'];calls=[]
    hooks=[b.register_forward_hook(lambda m,i,o,j=j:calls.append(j)) for j,b in enumerate(loop.backbone.blocks)]
    ref=target(z);got=loop(z);loss=(ref.exp()*(ref-got)).sum(-1).mean();loss.backward()
    for h in hooks:h.remove()
    assert calls==pre_route() and calls.count(6)==calls.count(11)==1
    assert torch.isfinite(loop.repeat_gate.grad) and loop.repeat_gate.grad.abs()>0
    assert all(p.grad is None for p in loop.parameters() if not p.requires_grad)
    gates=dict(both_initial_logprobs_bitwise_original=True,common_initial_parameters_exact=True,actual_calls=calls,
               zero_gate_gradient=float(loop.repeat_gate.grad),frozen_boundaries_no_grad=True,
               parameters={n:cs.parameter_counts(m) for n,m in models.items()})
    write(a.out/'gates.json',gates);print('GATES PASS',gates,flush=True)
    del models,loop,bp,lp,ref,got,loss,native,z
    with np.load(old/'evaluation_original_1step.npz') as data:
        expected_teacher=data['teacher_tokens'].copy();expected_original=data['student_tokens'].copy()
    evaluation=dict(tokenizer='google-bert/bert-base-uncased',teacher={},models={},protocol=protocol)
    @torch.no_grad()
    def evaluate(name,model):
        gen=torch.Generator(device='cuda').manual_seed(202611061)
        predictions=[];teacher_tokens=[];kl=[];agreement=[]
        for _ in range(32):
            z=torch.randn(8,128,teacher.vocab_size,device='cuda',generator=gen)
            ref=target(z);got=model(z);ys=got.argmax(-1);yt=ref.argmax(-1)
            predictions.append(ys.cpu());teacher_tokens.append(yt.cpu())
            kl.extend((ref.exp()*(ref-got)).sum(-1).mean(-1).cpu().tolist())
            agreement.extend((ys==yt).float().mean(-1).cpu().tolist())
        ys,yt=torch.cat(predictions),torch.cat(teacher_tokens)
        np.testing.assert_array_equal(yt.numpy(),expected_teacher)
        if name=='initial':np.testing.assert_array_equal(ys.numpy(),expected_original)
        ent=[]
        for row in ys:
            _,counts=torch.unique(row,return_counts=True);ent.append(float(torch.special.entr(counts.float()/counts.sum()).sum()))
        row=dict(agreement=float(np.mean(agreement)),kl=float(np.mean(kl)),entropy=float(np.mean(ent)),
                 per_sequence_agreement=agreement,per_sequence_kl=kl)
        evaluation['models'][name]=row
        np.savez_compressed(a.out/f'evaluation_{name}.npz',student_tokens=ys.numpy(),teacher_tokens=yt.numpy())
        write(a.out/'evaluation.json',evaluation);print('EVAL',name,row['agreement'],row['kl'],flush=True)

    m=Model(False).eval();evaluate('initial',m);del m
    fitted={}
    for name in ['base','pre']:
        model=Model(name=='pre').eval()
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.Adam(params,lr=a.lr)
        generator=torch.Generator(device='cuda').manual_seed(20261106)
        directory=a.out/name;directory.mkdir();curve=[];begin=time.monotonic()
        for step in range(1,2001):
            z=torch.randn(8,128,teacher.vocab_size,device='cuda',generator=generator)
            ref=target(z);optimizer.zero_grad(set_to_none=True);got=model(z)
            loss=(ref.exp()*(ref-got)).sum(-1).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite KL')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
            record=dict(step=step,kl=float(loss.detach()),norm=float(norm),seconds=time.monotonic()-begin,
                        gate=float(model.repeat_gate.tanh().detach()) if name=='pre' else None)
            curve.append(record)
            if step%500==0:
                cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,step,curve,dict(protocol,arm=name))
                write(directory/'curve.json',curve);print('TRAIN',name,record,flush=True)
        os.link(directory/'last.pt',directory/'checkpoint_step2000.pt')
        write(directory/'completion.json',dict(checkpoint_sha256=digest(directory/'last.pt'),seconds=time.monotonic()-begin,
            generator_sha256=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),gate=curve[-1]['gate']))
        evaluate('trained_'+name,model);fitted[name]=model
        del optimizer,params,z,ref,got,loss
    assert json.loads((a.out/'base/completion.json').read_text())['generator_sha256']==json.loads((a.out/'pre/completion.json').read_text())['generator_sha256']
    functions={'base':fitted['base'],'pre':fitted['pre'],'original_1step':lambda z:lens.model_logprobs(teacher,z,0.,1.),'original_2step':target}
    timing={}
    with torch.no_grad():
        for batch in [1,8]:
            def invoke(fn):return fn(torch.randn(batch,128,teacher.vocab_size,device='cuda')).argmax(-1)
            rows={k:[] for k in functions}
            for fn in functions.values():
                for _ in range(5):invoke(fn)
            torch.cuda.synchronize();rng=random.Random(20261106+batch)
            for _ in range(40):
                names=list(functions);rng.shuffle(names)
                for name in names:
                    torch.cuda.synchronize();begin=time.perf_counter();out=invoke(functions[name]);torch.cuda.synchronize()
                    rows[name].append(1000*(time.perf_counter()-begin))
            timing[str(batch)]={k:dict(raw_ms=v,median_ms=float(np.median(v)),p90_ms=float(np.quantile(v,.9))) for k,v in rows.items()}
    write(a.out/'timing.json',dict(batches=timing,scope='Same-allocation eager generation, fresh vocabulary noise through argmax, no loading/tokenizer/scorer;5warmup/40randomized trials'))
    assert hashes=={p:digest(p) for p in hashes}
    write(a.out/'complete.json',dict(status='complete',source_hashes_unchanged=True,identical_training_noise=True,
        original_and_target256_tokens_exact=True,seconds=time.monotonic()-started))


if __name__=='__main__':main()
