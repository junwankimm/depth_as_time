"""Bounded selective-recurrence pilot; all CUDA must run under Slurm.

Separate from the established sharing modules. Zero-based routes are fixed
before outcomes. Frozen-loop failures are not tests of trained recurrence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'depth_as_time/results/continuation_20261103/native_attention_seed1/mlp_anchor6/checkpoint_step100000.pt'
PARENT_EVAL = ROOT / 'depth_as_time/results/continuation_20261103/native_attention_seed1_100000_n1024_mlp_anchor6.npz'


def route_indices(name):
    if name == 'base':
        return list(range(12))
    if name == 'middle':
        return list(range(8)) + list(range(4, 8)) + list(range(8, 12))
    if name == 'late':
        return list(range(12)) + list(range(8, 12))
    raise ValueError('Unknown fixed route: ' + name)


def flow_update(x, prediction, t0, t1):
    # Match algo.FMLM.generate_samples gamma0 operation ordering.
    return ((1. - t1) / (1. - t0)) * x + ((t1 - t0) / (1. - t0)) * prediction


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['smoke', 'run'], required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Slurm required')
    import numpy as np
    import torch
    from depth_as_time import lens, component_share as cs
    from depth_as_time.native_attention_share import NativeAttentionShared, validate_phase_metadata
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(20261106)
    sources = [Path(__file__), ROOT/'models/dit.py', ROOT/'utils.py', Path(cs.__file__), Path(lens.__file__),
               ROOT/'depth_as_time/native_attention_share.py', ROOT/'depth_as_time/audit_generation_quality.py',
               ROOT/'depth_as_time/probe_onestep.py', ROOT/'docs/superpowers/plans/2026-11-06-loop-quality-pilot.md']
    weights = Path(lens.CKPT_DIR)/'FMLM-B-LM1B'
    hashes = {str(x): digest(x) for x in sources + [PARENT, PARENT_EVAL, weights/'model.safetensors', weights/'config.json']}
    for src in sources:
        shutil.copy2(src, a.out/src.name)
    protocol = dict(parent=str(PARENT), source_sha256=hashes, training_seed=20261106,
                    evaluation_seed=202611061, n=256, batch_size=8, updates=2000, lr=1e-4,
                    routes={k: route_indices(k) for k in ['base','middle','late']},
                    objective='KL(original gamma0 two-step || single-outer-step student), reset Adam, no hints',
                    job_id=os.environ['SLURM_JOB_ID'], torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    mode=a.mode)
    write(a.out/'protocol.json', protocol)
    teacher = lens.load_backbone('FMLM-B-LM1B', 'cuda').eval().requires_grad_(False)
    ck = torch.load(PARENT, map_location='cpu', weights_only=False)
    validate_phase_metadata(ck['metadata'])
    if ck['step'] != 100000:
        raise ValueError('Wrong parent step')
    lut = lens.TimeLUT(teacher.vocab_size)
    schedules = {n: lens.fmlm_step_times(lut, n) for n in [1,2,4]}
    write(a.out/'schedules.json', schedules)
    # Keep coefficient arithmetic in float32, exactly as the native GPU sampler.
    device_schedules = {n:[(s,t,torch.tensor(ts,device='cuda'),torch.tensor(tt,device='cuda'))
                             for s,t,ts,tt,_ in rows] for n,rows in schedules.items()}

    class Looped(NativeAttentionShared):
        def __init__(self, route):
            super().__init__(teacher, 6, 5, 8)
            self.route = route

        def forward(self, z):
            model = self.backbone
            with torch.autocast('cuda', enabled=False):
                h = model.vocab_embed(z)
                c = cs.task_condition(model, z.shape[0])
                rotary = model.rotary_emb(h)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for idx in route_indices(self.route):
                    h = model.blocks[idx](h, rotary, c=c, seqlens=None)
                logits = model.output_layer(h, c=c).float()
            return (30. * torch.tanh(logits/30.)).log_softmax(-1)

    def load(route, state=None):
        model = Looped(route).eval()
        params = {n: p for n,p in model.named_parameters() if p.requires_grad}
        state = ck['trainable'] if state is None else state
        if params.keys() != state.keys():
            raise ValueError('Parameter schema mismatch')
        with torch.no_grad():
            for n,p in params.items():
                p.copy_(state[n])
        if cs.parameter_counts(model) != dict(whole_model=85040186,blocks=37830144,trainable=37830144):
            raise ValueError('Unexpected capacity')
        return model

    @torch.no_grad()
    def multi(z, steps):
        x = z
        for i,(s,t,ts,tt) in enumerate(device_schedules[steps]):
            lp = lens.model_logprobs(teacher,x,s,t)
            if i+1 == steps:
                return lp
            x = flow_update(x, lp.exp(), ts, tt)

    @torch.no_grad()
    def independent_multi(z, steps):
        # Independent tensor-time transcription of repository FMLM sampler.
        vals = torch.linspace(0,1,steps+1,device='cuda')
        x = z
        for i in range(steps):
            ts = lut.tau_to_t(vals[i].expand(len(z)))
            tn = lut.tau_to_t(vals[i+1].expand(len(z)))
            tt = 1. - (1. - tn)
            target = lut.t_to_tau(tt)
            lp = lens.model_logprobs(teacher,x,vals[i].expand(len(z)),target)
            if i+1 == steps:
                return lp
            wz = ((1.-tt)/(1.-ts)).view(-1,1,1)
            wd = ((tt-ts)/(1.-ts)).view(-1,1,1)
            x = wz*x + wd*lp.exp()

    z = torch.randn(8,128,teacher.vocab_size,device='cuda')
    model = load('base')
    gates = {}
    with torch.no_grad():
        native = cs.ComponentShared.forward(model,z)
        gates['base_bitwise_parent'] = torch.equal(native,model(z))
        old_gen = torch.Generator(device='cuda').manual_seed(20261117)
        old_z = torch.randn(8,128,teacher.vocab_size,device='cuda',generator=old_gen)
        with np.load(PARENT_EVAL) as saved:
            np.testing.assert_array_equal(model(old_z).argmax(-1).cpu().numpy(),saved['student_tokens'][:8])
            np.testing.assert_array_equal(lens.model_logprobs(teacher,old_z,0.,1.).argmax(-1).cpu().numpy(),saved['teacher_tokens'][:8])
        gates['historical_parent_and_original_first8_tokens_exact'] = True
        del old_z
        gates['one_step_bitwise_direct'] = torch.equal(multi(z,1),lens.model_logprobs(teacher,z,0.,1.))
        for n in [2,4]:
            actual, expected = multi(z,n), independent_multi(z,n)
            gates[f'sampler{n}_max_error'] = float((actual-expected).abs().max())
            gates[f'sampler{n}_tokens_equal'] = torch.equal(actual.argmax(-1),expected.argmax(-1))
            if not torch.equal(actual, expected):
                raise RuntimeError(f'Sampler{n} must match independent formula bitwise')
    identities = {n:id(p) for n,p in model.named_parameters()}
    for route in ['base','middle','late']:
        model.route = route
        calls = []
        handles = [b.register_forward_hook(lambda m,i,o,j=j: calls.append(j)) for j,b in enumerate(model.backbone.blocks)]
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            target = multi(z,2)
        got = model(z)
        loss = (target.exp()*(target-got)).sum(-1).mean()
        loss.backward()
        for handle in handles:
            handle.remove()
        assert calls == route_indices(route)
        assert identities == {n:id(p) for n,p in model.named_parameters()}
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        grad = model.backbone.blocks[6 if route=='middle' else 10].attn_qkv.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
        gates[route] = dict(actual_block_calls=calls,finite_loss=float(loss.detach()),repeated_gradient_nonzero=True,
                            unchanged_parameter_objects=True,frozen_boundaries_no_grad=True)
    assert gates['base_bitwise_parent'] and gates['one_step_bitwise_direct']
    write(a.out/'gates.json', gates)
    print('GATES PASS', json.dumps(gates),flush=True)
    del model,z,target,got,loss,native,actual,expected
    if a.mode == 'smoke':
        write(a.out/'complete.json', dict(seconds=time.monotonic()-started,status='passed'))
        return

    evaluation = dict(tokenizer='google-bert/bert-base-uncased',teacher={},models={},protocol=protocol,
                      teacher_reference='Original uncompressed FMLM two external steps, gamma0')
    common_teacher = None

    @torch.no_grad()
    def evaluate(name, fn):
        nonlocal common_teacher
        gen = torch.Generator(device='cuda').manual_seed(protocol['evaluation_seed'])
        ys, yt, kls, agree = [], [], [], []
        for _ in range(32):
            z = torch.randn(8,128,teacher.vocab_size,device='cuda',generator=gen)
            target, got = multi(z,2), fn(z)
            ids, ref = got.argmax(-1),target.argmax(-1)
            ys.append(ids.cpu());yt.append(ref.cpu())
            kls.extend((target.exp()*(target-got)).sum(-1).mean(-1).cpu().tolist())
            agree.extend((ids==ref).float().mean(-1).cpu().tolist())
        ys,yt = torch.cat(ys),torch.cat(yt)
        if common_teacher is None:
            common_teacher = yt
        assert torch.equal(common_teacher,yt)
        entropy = []
        for row in ys:
            _,counts = torch.unique(row,return_counts=True)
            entropy.append(float(torch.special.entr(counts.float()/counts.sum()).sum()))
        row = dict(agreement=float(np.mean(agree)),kl=float(np.mean(kls)),per_sequence_agreement=agree,
                   per_sequence_kl=kls,entropy=float(np.mean(entropy)))
        evaluation['models'][name] = row
        np.savez_compressed(a.out/f'evaluation_{name}.npz',student_tokens=ys.numpy(),teacher_tokens=yt.numpy())
        write(a.out/'evaluation.json',evaluation)
        print('EVAL',name,'agreement',row['agreement'],'KL',row['kl'],flush=True)

    evaluate('original_1step',lambda z: multi(z,1))
    evaluate('original_4step',lambda z: multi(z,4))
    for route in ['base','middle','late']:
        model = load(route)
        evaluate('untrained_'+route,model)
        directory = a.out/route
        directory.mkdir()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params,lr=1e-4)
        generator = torch.Generator(device='cuda').manual_seed(protocol['training_seed'])
        curve = []
        begin = time.monotonic()
        metadata = dict(protocol,route=route)
        for step in range(1,2001):
            z = torch.randn(8,128,teacher.vocab_size,device='cuda',generator=generator)
            with torch.no_grad():
                target = multi(z,2)
            optimizer.zero_grad(set_to_none=True)
            got = model(z)
            loss = (target.exp()*(target-got)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite KL')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
            curve.append(dict(step=step,kl=float(loss.detach()),norm=float(norm),seconds=time.monotonic()-begin))
            if step%500==0:
                cs.save_checkpoint(directory/'last.pt',model,optimizer,generator,step,curve,metadata)
                write(directory/'curve.json',curve)
                print('TRAIN',route,curve[-1],flush=True)
        os.link(directory/'last.pt',directory/'checkpoint_step2000.pt')
        write(directory/'completion.json',dict(generator_sha256=hashlib.sha256(generator.get_state().cpu().numpy().tobytes()).hexdigest(),
                    seconds=time.monotonic()-begin,checkpoint_sha256=digest(directory/'last.pt')))
        evaluate('trained_'+route,model)
        del model,optimizer,params,z,target,got,loss
        torch.cuda.empty_cache()
    # Same generator state proves identical noise exposure, not identical compute.
    states = [json.loads((a.out/r/'completion.json').read_text())['generator_sha256'] for r in ['base','middle','late']]
    assert len(set(states))==1

    models = {}
    for route in ['base','middle','late']:
        state = torch.load(a.out/route/'last.pt',map_location='cpu',weights_only=False)
        models['loop_'+route] = load(route,state['trainable'])
        del state
    functions = {**models,**{f'original_{n}step':(lambda z,n=n:multi(z,n)) for n in [1,2,4]}}
    timings = dict(protocol='Eager no_grad; fresh Gaussian through argmax, synchronized wall and CUDA time; no tokenization/loading/scoring; schedules precomputed for all methods',
                   trials=40,warmup=5,batches={})
    with torch.no_grad():
        for batch in [1,8]:
            samples = {name:[] for name in functions}
            def invoke(fn):
                return fn(torch.randn(batch,128,teacher.vocab_size,device='cuda')).argmax(-1)
            for fn in functions.values():
                for _ in range(5):
                    invoke(fn)
            torch.cuda.synchronize()
            rng = random.Random(20261106+batch)
            for _ in range(40):
                names = list(functions)
                rng.shuffle(names)
                for name in names:
                    start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    wall = time.perf_counter()
                    start.record()
                    result = invoke(functions[name])
                    end.record()
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter()-wall)*1000
                    samples[name].append(dict(wall_ms=elapsed,cuda_ms=start.elapsed_time(end)))
            timings['batches'][str(batch)] = {name:dict(raw=rows,wall_median_ms=float(np.median([v['wall_ms'] for v in rows])),
                    wall_p90_ms=float(np.quantile([v['wall_ms'] for v in rows],.9)),cuda_median_ms=float(np.median([v['cuda_ms'] for v in rows])))
                    for name,rows in samples.items()}
    timings['peak_process_memory_bytes'] = torch.cuda.max_memory_allocated()
    timings['memory_scope'] = 'Whole pilot including training and multiple resident models; not per-method inference memory.'
    write(a.out/'timing.json',timings)
    after = {path:digest(path) for path in hashes}
    assert after == hashes
    write(a.out/'complete.json',dict(status='complete',seconds=time.monotonic()-started,source_parent_unchanged=True,
               identical_training_noise=True,parameter_count=85040186,trainable=37830144))


if __name__ == '__main__':
    main()
