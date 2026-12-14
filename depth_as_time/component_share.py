"""Fixed-task component sharing in the one-step FMLM teacher.

Slot indices are zero-based. Attention and shared MLPs use the declared teacher
donor (default 5); the anchor uses its own teacher MLP or an independent clone
of the shared MLP (anchor_init=shared, equal initial function across slots).
Norms and folded AdaLN vectors remain per-slot. All block parameters train;
embedding, task conditioning and head stay frozen. Dropout is disabled during
both distillation and evaluation. This compresses parameters, not block calls.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time

# Keep experiment metadata inspectable on login nodes without PyTorch.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = nn = F = None


VARIANTS = ('all',) + tuple(f'anchor{i}' for i in range(12)) + ('attention_only', 'untied_folded')


def parse_variants(spec):
    values = spec.split(',')
    if len(values) != len(set(values)) or any(v not in VARIANTS for v in values):
        raise ValueError(f'Choose unique comma-separated variants from {VARIANTS}')
    return values


def batch_sizes(n, batch_size):
    if n <= 0 or batch_size <= 0:
        raise ValueError('Evaluation size and batch size must be positive')
    return [min(batch_size, n - start) for start in range(0, n, batch_size)]


def validate_resume(saved, requested):
    changed = [k for k in sorted(set(saved) | set(requested)) if saved.get(k) != requested.get(k)]
    if changed:
        raise ValueError('Resume metadata mismatch: ' + ', '.join(changed))


def validate_run_resume(saved, requested):
    """Independent variants may resume separately; scientific settings remain fixed."""
    if not set(parse_variants(requested['variants'])).issubset(parse_variants(saved['variants'])):
        raise ValueError('Resume variants must be a subset of the original experiment')
    validate_resume({k: v for k, v in saved.items() if k != 'variants'},
                    {k: v for k, v in requested.items() if k != 'variants'})



def resume_variant(path, resume):
    """An absent later variant is unstarted; an incomplete directory is unsafe."""
    if not resume or not path.exists():
        return False
    if not (path / 'last.pt').is_file():
        raise ValueError(f'Missing resume checkpoint: {path / "last.pt"}')
    return True


def task_condition(backbone, batch_size=1):
    device = next(backbone.parameters()).device
    # The original DIT computes time embeddings in fp32, before block autocast.
    with torch.autocast(device.type, enabled=False):
        zero = torch.zeros(batch_size, device=device)
        one = torch.ones(batch_size, device=device)
        return F.silu(backbone.sigma_map(zero) + backbone.sigma_map_prime(one))


class FoldedAdaLN(nn.Module if nn is not None else object):
    def __init__(self, value):
        super().__init__()
        self.value = nn.Parameter(value.detach().float().reshape(-1).clone())

    def forward(self, c):
        # Autocast does not cast a bare Parameter; preserve the teacher Linear's
        # bf16 output explicitly while retaining fp32 optimizer master weights.
        return self.value.to(torch.bfloat16).unsqueeze(0).expand(c.shape[0], -1)


class ComponentShared(nn.Module if nn is not None else object):
    def __init__(self, teacher, variant='all', donor=5, fold_batch_size=1, anchor_init='own', anchor_source=None):
        super().__init__()
        parse_variants(variant)
        self.variant, self.donor = variant, donor
        self.depth = self.K = len(teacher.blocks)
        anchor = int(variant[len('anchor'):]) if variant.startswith('anchor') else None
        if anchor_init not in ('own', 'shared'):
            raise ValueError('anchor_init must be own or shared')
        if anchor_source is not None and (anchor_init != 'own' or anchor is None
                                          or not 0 <= anchor_source < self.depth):
            raise ValueError('anchor_source requires an anchored own-init variant and a valid teacher slot')
        if anchor_init == 'shared' and variant != 'all' and anchor is None:
            raise ValueError('Shared initialization requires all-shared or anchored sharing')
        if not 0 <= donor < self.depth or (anchor is not None and anchor >= self.depth):
            raise ValueError('Donor/anchor outside teacher depth')
        if getattr(teacher, 'sigma_map_prime', None) is None:
            raise ValueError('This experiment requires the two-time FMLM teacher')
        self.backbone = copy.deepcopy(teacher)
        self.backbone.requires_grad_(False)
        if fold_batch_size <= 0:
            raise ValueError('fold_batch_size must be positive')
        self.fold_batch_size = fold_batch_size
        # CUDA singleton and batched time GEMMs can round differently. Fold
        # with the declared training shape, then gate every evaluation shape.
        c = task_condition(teacher, fold_batch_size)
        device = c.device
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            for source, block in zip(teacher.blocks, self.backbone.blocks):
                values = source.adaLN_modulation(c)
                if not torch.equal(values, values[:1].expand_as(values)):
                    raise RuntimeError('Fixed-task AdaLN differs within the batch')
                block.adaLN_modulation = FoldedAdaLN(values[0])
        blocks = self.backbone.blocks
        if variant != 'untied_folded':
            # Anchor=donor still needs its own MLP parameter object.
            shared_mlp = copy.deepcopy(blocks[donor].mlp) if anchor == donor else blocks[donor].mlp
            if anchor is not None and anchor_init == 'shared':
                blocks[anchor].mlp = copy.deepcopy(shared_mlp)
            elif anchor_source is not None:
                blocks[anchor].mlp = copy.deepcopy(teacher.blocks[anchor_source].mlp)
            for i, block in enumerate(blocks):
                block.attn_qkv = blocks[donor].attn_qkv
                block.attn_out = blocks[donor].attn_out
                if variant != 'attention_only' and i != anchor:
                    block.mlp = shared_mlp
        blocks.requires_grad_(True)
        self.eval()

    def forward(self, z, return_hidden=False):
        model = self.backbone
        with torch.autocast(z.device.type, enabled=False):
            h = model.vocab_embed(z)
            c = task_condition(model, z.shape[0])
            rotary = model.rotary_emb(h)
        hs = []
        with torch.autocast(z.device.type, dtype=torch.bfloat16):
            for block in model.blocks:
                h = block(h, rotary, c=c, seqlens=None)
                if return_hidden:
                    hs.append(h)
            logits = model.output_layer(h, c=c).float()
        logp = (30.0 * torch.tanh(logits / 30.0)).log_softmax(-1)
        return (logp, hs) if return_hidden else logp


def parameter_counts(model):
    blocks = model.backbone.blocks if isinstance(model, ComponentShared) else model.blocks
    return {'whole_model': sum(p.numel() for p in model.parameters()),
            'blocks': sum(p.numel() for p in blocks.parameters()),
            'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def save_checkpoint(path, student, optimizer, generator, step, curve, metadata):
    # Save unique trainable tensors only: frozen teacher components reconstruct
    # from the declared checkpoint, and tied aliases reconstruct in __init__.
    state = {name: p.detach().cpu() for name, p in student.named_parameters() if p.requires_grad}
    payload = {'trainable': state, 'optimizer': optimizer.state_dict(),
               'generator': generator.get_state(), 'step': step, 'curve': curve,
               'metadata': metadata}
    temporary = str(path) + '.tmp'
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, student, optimizer, generator, metadata):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    saved_metadata = dict(ck['metadata'])
    if 'anchor_init' in metadata:
        saved_metadata.setdefault('anchor_init', 'own')
    if 'anchor_source' in metadata:
        saved_metadata.setdefault('anchor_source', None)
    if 'hidden_weight' in metadata:
        saved_metadata.setdefault('hidden_weight', 1.0)
    validate_resume(saved_metadata, metadata)
    parameters = {n: p for n, p in student.named_parameters() if p.requires_grad}
    if set(parameters) != set(ck['trainable']):
        raise ValueError('Resume trainable architecture mismatch')
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(ck['trainable'][name])
    optimizer.load_state_dict(ck['optimizer'])
    generator.set_state(ck['generator'])
    return ck['step'], ck['curve']


def combine_losses(hidden, kl, hidden_weight=1.0, lam=1.0):
    return lam * kl if hidden_weight == 0 else hidden_weight * hidden + lam * kl


def distill_loss(student, teacher, z, lam=1.0, hidden_weight=1.0):
    from depth_as_time import lens
    with torch.no_grad():
        states, c = lens.hidden_states(teacher, z, 0., 1.)
        target = lens.readout(teacher, states[-1], c)
    logp, hidden = student(z, return_hidden=True)
    lh = sum(((h.float() - t.float()).square().sum((-1, -2)) /
              t.float().square().sum((-1, -2)).clamp_min(1e-12)).mean()
             for h, t in zip(hidden, states[1:])) / len(hidden)
    kl = (target.exp() * (target - logp)).sum(-1).mean()
    return combine_losses(lh, kl, hidden_weight, lam), lh, kl


def evaluate(student, teacher, info, n, batch_size, seed, out_path):
    from depth_as_time import lens
    generator = torch.Generator(device='cuda').manual_seed(seed)
    kl, agreement, student_tokens, teacher_tokens = [], [], [], []
    with torch.no_grad():
        for size in batch_sizes(n, batch_size):
            # Pad a partial final batch to preserve the time-GEMM shape.
            # Dummy rows are never included in metrics or saved token arrays.
            z = torch.randn(batch_size, info['length'], info['vocab'], device='cuda', generator=generator)
            target = lens.model_logprobs(teacher, z, 0., 1.)[:size]
            result = student(z)[:size]
            ys, yt = result.argmax(-1), target.argmax(-1)
            kl.extend((target.exp() * (target - result)).sum(-1).mean(-1).cpu().tolist())
            agreement.extend((ys == yt).float().mean(-1).cpu().tolist())
            student_tokens.append(ys.cpu())
            teacher_tokens.append(yt.cpu())
    import numpy as np
    np.savez_compressed(out_path, kl=np.asarray(kl), agreement=np.asarray(agreement),
                        student_tokens=torch.cat(student_tokens).numpy(),
                        teacher_tokens=torch.cat(teacher_tokens).numpy())
    return {'n': n, 'seed': seed, 'kl_teacher': sum(kl) / n,
            'agree_teacher': sum(agreement) / n}


def fold_gate(teacher, info, batch_size, seed, eval_batch_size=None):
    """Require exact outputs using the training fold at each actual batch shape."""
    from depth_as_time import lens
    folded = ComponentShared(teacher, 'untied_folded', fold_batch_size=batch_size)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    checks = []
    with torch.no_grad():
        for size in sorted({batch_size, eval_batch_size or batch_size}):
            z = torch.randn(size, info['length'], info['vocab'], device='cuda', generator=generator)
            expected = lens.model_logprobs(teacher, z, 0., 1.)
            actual = folded(z)
            delta = float((actual - expected).abs().max())
            if not torch.equal(actual, expected):
                raise RuntimeError(f'Untied folded identity failed at batch {size}: max logp error {delta:g}; '
                                   'training/evaluation batch shapes must have identical conditioning numerics')
            checks.append({'batch_size': size, 'max_abs_logp_error': delta})
    return {'exact': True, 'fold_batch_size': batch_size, 'checks': checks}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', default='FMLM-B-LM1B')
    p.add_argument('--variants', default='all,anchor5,anchor6,anchor7')
    p.add_argument('--donor', type=int, default=5, help='Fixed teacher slot for shared attention/MLP initialization')
    p.add_argument('--anchor-init', choices=('own', 'shared'), default='own',
                   help='Own teacher MLP or independent clone of common donor at the reserved slot')
    p.add_argument('--anchor-source', type=int, default=None,
                   help='For own initialization, transplant this teacher MLP into the reserved slot')
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--eval-n', type=int, default=128)
    p.add_argument('--eval-batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lam', type=float, default=1.0)
    p.add_argument('--hidden-weight', type=float, default=1.0,
                   help='Weight on all-layer hidden matching; zero is endpoint-KL-only')
    p.add_argument('--checkpoint-every', type=int, default=100)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    return p.parse_args(argv)


def write_json(path, value):
    temporary = str(path) + '.tmp'
    with open(temporary, 'w') as stream:
        json.dump(value, stream, indent=2)
    os.replace(temporary, path)


def main(argv=None):
    args = parse_args(argv)
    variants = parse_variants(args.variants)
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU experiment requires a Slurm allocation (account ny_sainingxie_advancing)')
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError('The Slurm container must provide CUDA PyTorch')
    if args.steps < 0 or args.lr <= 0 or args.checkpoint_every <= 0 or args.log_every <= 0:
        raise ValueError('Invalid steps, learning rate or logging/checkpoint interval')
    if not math.isfinite(args.hidden_weight) or args.hidden_weight < 0:
        raise ValueError('hidden-weight must be finite and nonnegative')
    batch_sizes(args.eval_n, args.eval_batch_size)
    if args.batch_size <= 0:
        raise ValueError('batch-size must be positive')
    if args.resume:
        if not args.out.is_dir():
            raise ValueError('--resume requires an existing experiment directory')
        with open(args.out / 'args.json') as stream:
            saved_args = json.load(stream)
        saved_args.setdefault('donor', 5)  # Runs predating this option used donor 5.
        saved_args.setdefault('anchor_init', 'own')
        saved_args.setdefault('anchor_source', None)
        saved_args.setdefault('hidden_weight', 1.0)
        invariant_keys = ('teacher', 'variants', 'batch_size', 'eval_n', 'eval_batch_size',
                          'seed', 'lr', 'lam', 'donor', 'anchor_init', 'anchor_source', 'hidden_weight')
        validate_run_resume({k: saved_args[k] for k in invariant_keys},
                            {k: vars(args)[k] for k in invariant_keys})
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    resume_states = {v: resume_variant(args.out / v, args.resume) for v in variants}
    # Delayed project imports keep --help and metadata tests usable on login.
    import sys
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    from depth_as_time import lens
    torch.manual_seed(args.seed)
    teacher = lens.load_backbone(args.teacher, 'cuda').eval().requires_grad_(False)
    if 'fmlm' not in str(teacher.config.algo.name).lower():
        raise ValueError('Expected an FMLM teacher, not an FLM denoiser')
    if getattr(teacher, 'is_di4c', False):
        raise ValueError('Di4C forward is outside this experiment')
    info = {'vocab': teacher.vocab_size, 'length': teacher.config.model.length}
    gate = fold_gate(teacher, info, args.batch_size, args.seed + 900001, args.eval_batch_size)
    print('[fold gate]', json.dumps(gate), flush=True)
    if not args.resume:
        write_json(args.out / 'fold_gate.json', gate)
        write_json(args.out / 'args.json', {**vars(args), 'out': str(args.out)})
    if args.anchor_init == 'shared' and not args.resume:
        generator = torch.Generator(device='cuda').manual_seed(args.seed + 900002)
        with torch.no_grad():
            z = torch.randn(args.batch_size, info['length'], info['vocab'], device='cuda', generator=generator)
            baseline = ComponentShared(teacher, 'all', donor=args.donor, fold_batch_size=args.batch_size)
            expected = baseline(z)
            del baseline
            checks = []
            for variant in variants:
                candidate = ComponentShared(teacher, variant, donor=args.donor,
                                            fold_batch_size=args.batch_size, anchor_init='shared')
                actual = candidate(z)
                if not torch.equal(actual, expected):
                    raise RuntimeError(f'Shared initialization changes initial function: {variant}')
                checks.append({'variant': variant, 'max_abs_logp_error': 0.0,
                               'parameters': parameter_counts(candidate)})
                del candidate, actual
            write_json(args.out / 'shared_init_gate.json', {'exact': True, 'checks': checks})
            print('[shared init gate]', json.dumps(checks), flush=True)
            del expected, z
    for variant in variants:
        out = args.out / variant
        continuing = resume_states[variant]
        if not continuing:
            out.mkdir(exist_ok=False)
        student = ComponentShared(teacher, variant, donor=args.donor, fold_batch_size=args.batch_size,
                                  anchor_init=args.anchor_init, anchor_source=args.anchor_source)
        parameters = [p for p in student.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(parameters, lr=args.lr)
        generator = torch.Generator(device='cuda').manual_seed(args.seed)
        metadata = {'version': 2, 'anchor_init': args.anchor_init, 'anchor_source': args.anchor_source,
                    'fold_batch_size': args.batch_size, 'teacher': args.teacher, 'variant': variant, 'donor': args.donor,
                    'depth': len(teacher.blocks), **info, 'seed': args.seed, 'lr': args.lr,
                    'lam': args.lam, 'hidden_weight': args.hidden_weight,
                    'batch_size': args.batch_size, 'eval_n': args.eval_n,
                    'eval_batch_size': args.eval_batch_size, 'dropout': False,
                    'parameter_shapes': {n: list(p.shape) for n, p in student.named_parameters()}}
        counts = {'teacher': parameter_counts(teacher), 'student': parameter_counts(student),
                  'block_applications': len(teacher.blocks), 'compute_speedup_claimed': False}
        start, curve = 0, []
        if continuing:
            start, curve = load_checkpoint(out / 'last.pt', student, optimizer, generator, metadata)
            if args.steps < start:
                raise ValueError(f'Requested steps {args.steps} precede saved step {start}')
        else:
            write_json(out / 'metadata.json', metadata)
            write_json(out / 'parameters.json', counts)
            initial = evaluate(student, teacher, info, args.eval_n, args.eval_batch_size,
                               args.seed + 1000003, out / 'initial.npz')
            write_json(out / 'initial.json', initial)
            save_checkpoint(out / 'last.pt', student, optimizer, generator, 0, curve, metadata)
            print(variant, 'initial', json.dumps(initial), 'parameters', json.dumps(counts), flush=True)
        started = time.monotonic()
        for step in range(start + 1, args.steps + 1):
            step_started = time.monotonic()
            z = torch.randn(args.batch_size, info['length'], info['vocab'], device='cuda', generator=generator)
            optimizer.zero_grad(set_to_none=True)
            loss, hidden, kl = distill_loss(student, teacher, z, args.lam, args.hidden_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{variant} nonfinite loss at step {step}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            record = {'step': step, 'loss': float(loss.detach()), 'hidden': float(hidden.detach()),
                      'kl': float(kl.detach()), 'grad_norm': float(norm),
                      'elapsed_seconds': time.monotonic() - started,
                      'step_seconds': time.monotonic() - step_started}
            curve.append(record)
            if step % args.log_every == 0 or step == start + 1:
                print(variant, json.dumps(record), flush=True)
            if step % args.checkpoint_every == 0:
                save_checkpoint(out / 'last.pt', student, optimizer, generator, step, curve, metadata)
                write_json(out / 'curve.json', curve)
        save_checkpoint(out / 'last.pt', student, optimizer, generator, args.steps, curve, metadata)
        write_json(out / 'curve.json', curve)
        final_path = out / f'eval_step{args.steps}.npz'
        if final_path.exists():
            # Explicit same-step resume can inspect/reconstruct state without
            # replacing the already archived held-out measurement.
            print(variant, 'preserving existing evaluation', str(final_path), flush=True)
            del student, optimizer, parameters
            if args.steps > start:
                del loss, hidden, kl, z
            torch.cuda.empty_cache()
            continue
        final = evaluate(student, teacher, info, args.eval_n, args.eval_batch_size,
                         args.seed + 1000003, final_path)
        final['step'] = args.steps
        write_json(out / f'eval_step{args.steps}.json', final)
        print(variant, 'final', json.dumps(final), flush=True)
        del student, optimizer, parameters
        if args.steps > start:
            del loss, hidden, kl, z
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
