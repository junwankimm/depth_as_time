"""Training-free FMLM component substitutions at zero-based recipient slots.

The core includes the learned LayerNorm weights and attention/MLP projections.
Modulation means all six AdaLN shifts, scales and gates. Every substitution is
evaluated on the same Gaussian inputs. Oracle norm matching uses the unmodified
recipient's per-token update norm; it is a diagnostic that uses teacher state.

Torch and the model loader are imported only by GPU execution, so selection,
argument validation and serialization can be checked on a CPU-only login node.
"""

import argparse
from contextlib import contextmanager, ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np


COMPONENTS = ('whole', 'core', 'modulation', 'attention', 'mlp')
COMPONENT_ATTRIBUTES = {
    'core': ('norm1', 'attn_qkv', 'attn_out', 'norm2', 'mlp'),
    'modulation': ('adaLN_modulation',),
    'attention': ('norm1', 'attn_qkv', 'attn_out'),
    'mlp': ('norm2', 'mlp'),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', default='FMLM-B-LM1B', help='Local checkpoint name or directory')
    parser.add_argument('--recipients', default='5,6,7', help='Comma-separated zero-based slots, or all')
    parser.add_argument('--donors', default='all', help='Comma-separated zero-based blocks, or all')
    parser.add_argument('--components', default=','.join(COMPONENTS))
    parser.add_argument('--n-samples', '--n_samples', dest='n_samples', type=int, default=16)
    parser.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--tau-s', type=float, default=0.0)
    parser.add_argument('--tau-t', type=float, default=1.0)
    parser.add_argument('--oracle-norm-match', action='store_true',
                        help='Also run explicitly oracle per-token update-norm-matched interventions')
    parser.add_argument('--identity-atol', type=float, default=0.02)
    parser.add_argument('--identity-rtol', type=float, default=0.002)
    parser.add_argument('--out', required=True, help='New JSON output file')
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args(argv)


def parse_indices(spec, depth):
    if depth <= 0:
        raise ValueError('model depth must be positive')
    if spec == 'all':
        return list(range(depth))
    try:
        indices = [int(item) for item in spec.split(',')]
    except (TypeError, ValueError) as exc:
        raise ValueError(f'invalid index list: {spec!r}') from exc
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('indices must be nonempty and unique')
    if any(index < 0 or index >= depth for index in indices):
        raise ValueError(f'indices must be zero-based in [0, {depth - 1}]')
    return indices


def batch_ranges(n_samples, batch_size):
    if n_samples <= 0 or batch_size <= 0:
        raise ValueError('n_samples and batch_size must be positive')
    return [(start, min(start + batch_size, n_samples))
            for start in range(0, n_samples, batch_size)]


def _independent_module_shell(module):
    """Copy module registries, sharing tensors without duplicating weights.

    A plain shallow nn.Module copy shares its _modules dictionary: assigning
    donor components would silently mutate the source. Copy each registry and
    hook dictionary before changing the shell instead.
    """
    shell = copy.copy(module)
    for name, value in vars(module).items():
        if name in ('_modules', '_parameters', '_buffers') or 'hooks' in name:
            if isinstance(value, (dict, set)):
                setattr(shell, name, copy.copy(value))
    return shell


@contextmanager
def substitute_block(model, recipient, donor, component):
    """Temporarily replace one slot, without modifying either source block."""
    depth = len(model.blocks)
    if component not in COMPONENTS:
        raise ValueError(f'unknown component {component!r}')
    if not (0 <= recipient < depth and 0 <= donor < depth):
        raise ValueError(f'recipient and donor must be zero-based in [0, {depth - 1}]')
    original, source = model.blocks[recipient], model.blocks[donor]
    for attr in ('n_heads', 'softcap', 'dropout', 'adaLN'):
        if getattr(original, attr, None) != getattr(source, attr, None):
            raise ValueError(f'incompatible block configuration: {attr}')
    if not getattr(original, 'adaLN', False):
        raise ValueError('transition dissection requires an AdaLN-conditioned FMLM block')
    replacement = _independent_module_shell(source if component == 'whole' else original)
    if component != 'whole':
        for attr in COMPONENT_ATTRIBUTES[component]:
            if not hasattr(source, attr) or not hasattr(original, attr):
                raise ValueError(f'block is missing component {attr}')
            setattr(replacement, attr, getattr(source, attr))
    try:
        model.blocks[recipient] = replacement
        yield replacement
    finally:
        model.blocks[recipient] = original


@contextmanager
def capture_block(block):
    """Capture input/output at this slot, always removing our hook."""
    captured = []

    def capture(module, args, kwargs, output):
        captured.append({'input': args[0].detach(), 'output': output.detach()})

    handle = block.register_forward_hook(capture, with_kwargs=True)
    try:
        yield captured
    finally:
        handle.remove()


@contextmanager
def oracle_norm_hook(block, target_norm, identity=False):
    """Match per-token residual-update L2 norms using unmodified teacher state.

    An exactly zero substituted update has no direction to rescale; it is left
    unchanged and counted. Identity interventions bypass all arithmetic so the
    control also checks the ordinary block implementation.
    """
    import torch
    observed = {}

    def match(module, args, output):
        x = args[0]
        observed['raw_output'] = output.detach()
        if identity:
            return None
        update = output.float() - x.float()
        norm = update.norm(dim=-1, keepdim=True)
        if target_norm.shape != norm.shape:
            raise ValueError('oracle target norm shape does not match block update')
        scale = torch.where(norm > 0, target_norm / norm.clamp_min(torch.finfo(norm.dtype).tiny),
                            torch.ones_like(norm))
        observed['unmatchable_nonzero_target'] = ((norm == 0) & (target_norm > 0)).sum(-2).squeeze(-1)
        return (x.float() + update * scale).to(output.dtype)

    handle = block.register_forward_hook(match)
    try:
        yield observed
    finally:
        handle.remove()


def sequence_metrics(reference, candidate, exp=np.exp):
    """Return per-sequence KL(reference || candidate) and token agreement."""
    kl = (exp(reference) * (reference - candidate)).sum(-1).mean(-1)
    agreement = ((reference.argmax(-1) == candidate.argmax(-1)) * 1.0).mean(-1)
    return kl, agreement


def write_result(path, result, overwrite=False):
    """Validate finite JSON before touching an existing destination."""
    serialized = json.dumps(result, indent=2, allow_nan=False) + '\n'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w' if overwrite else 'x') as stream:
        stream.write(serialized)


def _checkpoint_metadata(path):
    files = []
    for item in sorted(path.iterdir()):
        if item.is_file() and (item.name == 'config.json' or item.suffix in ('.bin', '.safetensors')
                               or item.name.endswith('.index.json')):
            stat = item.stat()
            entry = {'name': item.name, 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
            if item.suffix == '.json':
                entry['sha256'] = hashlib.sha256(item.read_bytes()).hexdigest()
            files.append(entry)
    return {'resolved_path': str(path.resolve()), 'files': files,
            'weight_identity': 'resolved local path plus weight size/mtime; weights were not hashed'}


def _one_capture(captured):
    if len(captured) != 1:
        raise RuntimeError(f'expected exactly one execution at recipient slot, got {len(captured)}')
    return captured[0]


def _finite_tensor(tensor, name):
    import torch
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f'nonfinite tensor in {name}')


def _residual_statistics(reference_io, actual_io, raw_output):
    import torch
    x = actual_io['input'].float()
    reference_input = reference_io['input'].float()
    baseline = reference_io['output'].float() - reference_input
    raw = raw_output.float() - x
    effective = actual_io['output'].float() - x
    baseline_norm = baseline.norm(dim=-1)
    raw_norm = raw.norm(dim=-1)
    effective_norm = effective.norm(dim=-1)
    cosine = torch.nn.functional.cosine_similarity(baseline, raw, dim=-1, eps=1e-12)
    diagnostics = {
        'recipient_input_norm': x.norm(dim=-1).mean(-1),
        'reference_update_norm_same_input': baseline_norm.mean(-1),
        'raw_update_norm_same_input': raw_norm.mean(-1),
        'effective_update_norm_same_input': effective_norm.mean(-1),
        'raw_update_cosine_with_reference': cosine.mean(-1),
        'raw_zero_update_tokens': (raw_norm == 0).sum(-1),
        'reference_zero_update_tokens': (baseline_norm == 0).sum(-1),
        'unmatchable_nonzero_target_tokens': ((raw_norm == 0) & (baseline_norm > 0)).sum(-1),
        'effective_output_norm': actual_io['output'].float().norm(dim=-1).mean(-1),
        'max_abs_recipient_input_difference': (x - reference_input).abs().flatten(1).amax(-1),
        'mean_absolute_update_norm_error': (effective_norm - baseline_norm).abs().mean(-1),
    }
    for key, value in diagnostics.items():
        _finite_tensor(value, key)
    # A substituted slot has an unchanged prefix. Otherwise these diagnostics
    # would compare updates on different inputs and cease to answer the question.
    if not torch.equal(x, reference_input):
        raise RuntimeError('recipient prefix changed: same-input residual comparison is invalid')
    return {key: value.cpu().tolist() for key, value in diagnostics.items()}


def run(args):
    """Execute in a Slurm GPU allocation. Return raw sequence-level records."""
    ranges = batch_ranges(args.n_samples, args.batch_size)
    if Path(args.out).exists() and not args.overwrite:
        raise FileExistsError(f'output exists (use --overwrite explicitly): {args.out}')
    components = args.components.split(',')
    if len(set(components)) != len(components) or any(c not in COMPONENTS for c in components):
        raise ValueError(f'components must be unique members of {COMPONENTS}')
    if not (0 <= args.tau_s <= args.tau_t <= 1):
        raise ValueError('times must satisfy 0 <= tau_s <= tau_t <= 1')
    if not (np.isfinite(args.identity_atol) and np.isfinite(args.identity_rtol)
            and args.identity_atol >= 0 and args.identity_rtol >= 0):
        raise ValueError('identity tolerances must be finite and nonnegative')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('SLURM_JOB_ID is required: run the transition probe inside a Slurm allocation')
    import torch
    # Existing model utilities use local absolute imports when launched as scripts.
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import lens

    path = Path(args.teacher)
    if not path.is_dir():
        path = Path(lens.CKPT_DIR) / args.teacher
    if not path.is_dir():
        raise FileNotFoundError(f'local checkpoint directory does not exist: {path}')
    if not torch.cuda.is_available():
        raise RuntimeError('run this probe on a GPU inside a Slurm allocation')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    input_generator = torch.Generator(device='cuda').manual_seed(args.seed)
    model = lens.load_backbone(str(path), 'cuda').eval()
    depth = len(model.blocks)
    recipients = parse_indices(args.recipients, depth)
    donors = parse_indices(args.donors, depth)
    sequence_length, vocab = int(model.config.model.length), int(model.vocab_size)
    rows = []
    for recipient in recipients:
        # Always include self donors, even when an explicit donor list omits them.
        for donor in dict.fromkeys(donors + [recipient]):
            for component in components:
                for oracle in ([False, True] if args.oracle_norm_match else [False]):
                    rows.append({'recipient': recipient, 'donor': donor, 'component': component,
                                 'oracle_norm_matching': oracle, 'identity_control': donor == recipient,
                                 'requested_donor': donor in donors, 'sequence_ids': [],
                                 'kl_reference_to_intervention': [], 'token_agreement': [],
                                 'identity_max_abs_logprob_error': [], 'identity_within_tolerance': [],
                                 'residual': {}})
    result = {
        'schema_version': 1, 'probe': 'fmlm_transition_dissection', 'status': 'running',
        'args': vars(args).copy(), 'checkpoint': _checkpoint_metadata(path),
        'model': {'depth': depth, 'sequence_length': sequence_length, 'vocab': vocab,
                  'torch_version': str(torch.__version__), 'device': torch.cuda.get_device_name(),
                  'input_dtype': 'float32', 'block_autocast_dtype': 'bfloat16'},
        'indices': 'zero-based', 'recipients': recipients, 'requested_donors': donors,
        'sample_distribution': 'independent standard Gaussian input, shared across all interventions',
        'kl_direction': 'KL(unmodified || intervention), token mean within each sequence',
        'component_semantics': {
            'whole': 'all donor block weights including AdaLN shifts/scales/gates',
            'core': 'donor norm1, QKV, attention output, norm2 and MLP; recipient AdaLN and gates',
            'modulation': 'donor six AdaLN shifts/scales/gates; recipient attention/MLP and norms',
            'attention': 'donor norm1, QKV and attention output; recipient AdaLN/gates and MLP/norm2',
            'mlp': 'donor norm2 and MLP; recipient AdaLN/gates and attention/norm1'},
        'oracle_definition': 'per-token update L2 norm from unmodified recipient on identical input; '
                             'zero donor updates remain zero; identity bypasses norm arithmetic',
        'residual_definition': 'per-sequence mean of token L2 norms; baseline and intervention share '
                               'the exact input at the recipient slot; cosine of raw updates',
        'identity_controls': {'atol': args.identity_atol, 'rtol': args.identity_rtol,
                              'all_passed': None},
        'interventions': rows, 'errors': [],
    }
    try:
        with torch.no_grad():
            for start, stop in ranges:
                z = torch.randn((stop - start, sequence_length, vocab), device='cuda',
                                generator=input_generator)
                with ExitStack() as stack:
                    reference_captures = {
                        index: stack.enter_context(capture_block(model.blocks[index]))
                        for index in recipients}
                    reference = lens.model_logprobs(model, z, args.tau_s, args.tau_t)
                _finite_tensor(reference, 'reference log probabilities')
                reference_io = {index: _one_capture(captured)
                                for index, captured in reference_captures.items()}
                for row in rows:
                    recipient, donor = row['recipient'], row['donor']
                    target_io = reference_io[recipient]
                    target_norm = (target_io['output'].float() - target_io['input'].float()).norm(
                        dim=-1, keepdim=True)
                    with substitute_block(model, recipient, donor, row['component']) as replacement:
                        with ExitStack() as stack:
                            oracle_observed = None
                            if row['oracle_norm_matching']:
                                oracle_observed = stack.enter_context(oracle_norm_hook(
                                    replacement, target_norm, identity=row['identity_control']))
                            captured = stack.enter_context(capture_block(replacement))
                            candidate = lens.model_logprobs(model, z, args.tau_s, args.tau_t)
                    _finite_tensor(candidate, 'intervention log probabilities')
                    actual_io = _one_capture(captured)
                    raw_output = (oracle_observed['raw_output'] if oracle_observed is not None
                                  else actual_io['output'])
                    diagnostics = _residual_statistics(target_io, actual_io, raw_output)
                    kl, agreement = sequence_metrics(reference, candidate, exp=torch.exp)
                    _finite_tensor(kl, 'KL')
                    _finite_tensor(agreement, 'agreement')
                    row['sequence_ids'].extend(range(start, stop))
                    row['kl_reference_to_intervention'].extend(kl.cpu().tolist())
                    row['token_agreement'].extend(agreement.cpu().tolist())
                    for key, value in diagnostics.items():
                        row['residual'].setdefault(key, []).extend(value)
                    if row['identity_control']:
                        difference = (reference - candidate).abs()
                        tolerance = args.identity_atol + args.identity_rtol * reference.abs()
                        row['identity_max_abs_logprob_error'].extend(
                            difference.flatten(1).amax(-1).cpu().tolist())
                        row['identity_within_tolerance'].extend(
                            (difference <= tolerance).flatten(1).all(-1).cpu().tolist())
                print(f'transition probe: completed sequences {start}:{stop} / {args.n_samples}', flush=True)
        identities = [passed for row in rows if row['identity_control']
                      for passed in row['identity_within_tolerance']]
        all_passed = bool(identities) and all(identities)
        result['identity_controls']['all_passed'] = all_passed
        for row in rows:
            row['summary'] = {
                'n_sequences': len(row['sequence_ids']),
                'mean_kl_reference_to_intervention': float(np.mean(row['kl_reference_to_intervention'])),
                'mean_token_agreement': float(np.mean(row['token_agreement'])),
            }
        result['status'] = 'complete' if all_passed else 'identity_control_failed'
        if not all_passed:
            raise RuntimeError('identity intervention failed bf16 tolerance; inspect controls before interpretation')
    except Exception as exc:
        if result['status'] == 'running':
            result['status'] = 'error'
        result['errors'].append({'type': type(exc).__name__, 'message': str(exc),
                                 'traceback': traceback.format_exc()})
        write_result(args.out, result, args.overwrite)
        raise
    write_result(args.out, result, args.overwrite)
    return result


if __name__ == '__main__':
    run(parse_args())
