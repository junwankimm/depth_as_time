"""Frozen FMLM weight substitutions: token-selective endpoint damage before compression.

Primary contrast: (MLP - attention damage at transition recipient) minus the
same difference at its next neighbor. Fixed original commitment groups and
confidence/frequency overlap weighting follow summarize_commit_retention.
Norm matching is explicitly oracle and applies to the WHOLE block update.
"""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from depth_as_time.probe_transition import (substitute_block, capture_block, oracle_norm_hook,
                                          _one_capture, _checkpoint_metadata)
from depth_as_time.summarize_commit_retention import matched_moments, summarize_moments


def signed_damage(reference_selected_logp, candidate_selected_logp):
    if reference_selected_logp.shape != candidate_selected_logp.shape:
        raise ValueError('Original-token log probability arrays must have identical shapes')
    damage = reference_selected_logp - candidate_selected_logp
    if not np.isfinite(damage).all():
        raise ValueError('Nonfinite token damage')
    return damage


def intervention_rows(transition, neighbor):
    if transition < 0 or neighbor != transition + 1:
        raise ValueError('Use a transition slot and its immediately following neighbor')
    return [dict(recipient=r, donor=d, component=c, oracle_norm_matching=o, identity_control=r == d)
            for r, other in [(transition, neighbor), (neighbor, transition)]
            for d in (other, r) for c in ('mlp', 'attention') for o in (False, True)]


@contextmanager
def weight_substitution(model, recipient, donor, component):
    """Reuse the safe module shell, but keep BOTH recipient normalizations."""
    if component not in ('mlp', 'attention'):
        raise ValueError('Only MLP or attention projection weights are substituted')
    original = model.blocks[recipient]
    with substitute_block(model, recipient, donor, component) as replacement:
        replacement.norm1, replacement.norm2 = original.norm1, original.norm2
        yield replacement


def primary_contrast(values, rows, transition, neighbor, oracle):
    selected = {}
    for i, row in enumerate(rows):
        if row['identity_control'] or row['oracle_norm_matching'] != oracle:
            continue
        key = row['recipient'], row['component']
        if key in selected:
            raise ValueError('Duplicate intervention cell')
        selected[key] = values[i]
    if set(selected) != {(r, c) for r in (transition, neighbor) for c in ('mlp', 'attention')}:
        raise ValueError('Missing intervention cell')
    return ((selected[transition, 'mlp'] - selected[transition, 'attention']) -
            (selected[neighbor, 'mlp'] - selected[neighbor, 'attention']))


def group_summary(delta, commit, confidence, frequency, valid, transition_depth):
    transition = commit == transition_depth
    left = valid & transition
    right = valid & np.isin(commit, [transition_depth - 1, transition_depth + 1])
    raw = summarize_moments((delta * left).sum(1), (delta * right).sum(1), left.sum(1), right.sum(1))
    raw.update(n_transition=int(left.sum()), n_neighbors=int(right.sum()))
    edges = np.quantile(confidence[valid], np.arange(1, 5) / 5)
    strata = np.digitize(confidence, edges) * 4 + np.digitize(frequency, [1, 3, 11])
    moments = matched_moments(delta, transition, strata, left | right, confidence)
    weight = moments['weight']
    matched = summarize_moments(moments['transition_sum'], moments['neighbor_sum'], weight, weight)
    matched.update(confidence_edges=edges.tolist(), effective_tokens_per_group=float(weight.sum()),
                   supported_sequences=int((weight > 0).sum()),
                   transition_coverage=float(weight.sum() / left.sum()) if left.sum() else 0.,
                   neighbor_coverage=float(weight.sum() / right.sum()) if right.sum() else 0.,
                   residual_confidence_difference=float((moments['balance_transition_sum'] -
                       moments['balance_neighbor_sum']).sum() / weight.sum()) if weight.sum() else None)
    return {'all_valid_token_mean': float(delta[valid].mean()), 'raw': raw, 'joint_matched': matched}


def run(args):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU execution requires a Slurm allocation')
    if args.n < 1 or args.batch_size < 1 or args.n % args.batch_size:
        raise ValueError('Use positive complete batches')
    if args.out.exists() or args.out.with_suffix('.npz').exists():
        raise FileExistsError(args.out)
    import torch
    from depth_as_time import lens
    from depth_as_time.elf.probe_pipeline import commit_depth
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    model = lens.load_backbone(args.teacher, 'cuda').eval().requires_grad_(False)
    if getattr(model, 'is_di4c', False):
        raise ValueError('Only ordinary fixed 0-to-1 FMLM without Di4C is supported')
    transition = 6 if args.teacher == 'FMLM-B-LM1B' else 4
    neighbor = transition + 1
    special_ids = [0, 100, 101, 102, 103] if transition == 6 else [50256]
    rows = intervention_rows(transition, neighbor)
    saved = {key: [] for key in ('y', 'commit', 'confidence', 'reference_selected_logp')}
    intervention = {key: [[] for _ in rows] for key in
                    ('damage', 'retention_loss', 'candidate_tokens', 'candidate_selected_logp',
                     'reference_update_norm', 'raw_update_norm', 'effective_update_norm')}
    controls = {'final_readout_max_abs_error': 0., 'final_readout_max_token_l2_error': 0.,
                'restoration_max_abs_error': 0., 'recipient_input_max_abs_error': 0.,
                'recipient_input_max_token_l2_error': 0., 'self_max_abs_logprob_error': 0.,
                'self_max_token_l2_logprob_error': 0., 'self_max_abs_block_output_error': 0.,
                'self_max_token_l2_block_output_error': 0.,
                'prefix_tokens': 0, 'all_exact_gates_passed': False}
    row_controls = [dict(max_absolute_update_norm_error=0., unmatchable_nonzero_targets=0) for _ in rows]
    generator = torch.Generator(device='cuda').manual_seed(args.seed)

    def max_errors(first, second, label):
        diff = first.float() - second.float()
        controls[label + '_max_abs_error'] = max(controls[label + '_max_abs_error'], diff.abs().max().item())
        controls[label + '_max_token_l2_error'] = max(controls[label + '_max_token_l2_error'], diff.norm(dim=-1).max().item())
        if not torch.equal(first, second):
            raise RuntimeError(f'Exact gate failed: {label}')

    with torch.no_grad():
        for start in range(0, args.n, args.batch_size):
            z = torch.randn(args.batch_size, int(model.config.model.length), model.vocab_size,
                            generator=generator, device='cuda')
            hs, c = lens.hidden_states(model, z, 0., 1.)
            tokens = []
            for h in hs:
                reference = lens.readout(model, h, c)
                tokens.append(reference.argmax(-1).cpu().numpy())
            ordinary = lens.model_logprobs(model, z, 0., 1.)
            max_errors(reference, ordinary, 'final_readout')
            del ordinary
            y = reference.argmax(-1)
            selected = reference.gather(-1, y[..., None]).squeeze(-1).cpu().numpy()
            saved['y'].append(tokens[-1])
            saved['commit'].append(commit_depth(np.stack(tokens)))
            saved['confidence'].append(np.exp(selected))
            saved['reference_selected_logp'].append(selected)
            for i, row in enumerate(rows):
                recipient = row['recipient']
                x, original_output = hs[recipient], hs[recipient + 1]
                target_norm = (original_output.float() - x.float()).norm(dim=-1, keepdim=True)
                with weight_substitution(model, recipient, row['donor'], row['component']) as replacement:
                    with ExitStack() as stack:
                        observed = stack.enter_context(oracle_norm_hook(replacement, target_norm,
                            identity=row['identity_control'])) if row['oracle_norm_matching'] else None
                        captured = stack.enter_context(capture_block(replacement))
                        candidate = lens.model_logprobs(model, z, 0., 1.)
                actual = _one_capture(captured)
                max_errors(actual['input'], x, 'recipient_input')
                if not torch.isfinite(candidate).all():
                    raise RuntimeError('Nonfinite intervention output')
                candidate_selected = candidate.gather(-1, y[..., None]).squeeze(-1).cpu().numpy()
                candidate_tokens = candidate.argmax(-1).cpu().numpy()
                intervention['damage'][i].append(signed_damage(selected, candidate_selected))
                intervention['retention_loss'][i].append((candidate_tokens != tokens[-1]).astype(np.float32))
                intervention['candidate_tokens'][i].append(candidate_tokens)
                intervention['candidate_selected_logp'][i].append(candidate_selected)
                raw_output = observed['raw_output'] if observed is not None else actual['output']
                raw_norm = (raw_output.float() - x.float()).norm(dim=-1)
                effective_norm = (actual['output'].float() - x.float()).norm(dim=-1)
                for key, value in [('reference_update_norm', target_norm.squeeze(-1)),
                                   ('raw_update_norm', raw_norm), ('effective_update_norm', effective_norm)]:
                    intervention[key][i].append(value.cpu().numpy())
                row_controls[i]['max_absolute_update_norm_error'] = max(
                    row_controls[i]['max_absolute_update_norm_error'],
                    (effective_norm - target_norm.squeeze(-1)).abs().max().item())
                row_controls[i]['unmatchable_nonzero_targets'] += int(
                    ((raw_norm == 0) & (target_norm.squeeze(-1) > 0)).sum())
                if row['identity_control']:
                    for name, a, b in [('logprob', candidate, reference), ('block_output', actual['output'], original_output)]:
                        diff = a.float() - b.float()
                        controls['self_max_abs_' + name + '_error'] = max(
                            controls['self_max_abs_' + name + '_error'], diff.abs().max().item())
                        controls['self_max_token_l2_' + name + '_error'] = max(
                            controls['self_max_token_l2_' + name + '_error'], diff.norm(dim=-1).max().item())
                        if not torch.equal(a, b):
                            raise RuntimeError(f'Self-substitution failed: {name}')
                del candidate
            restored = lens.model_logprobs(model, z, 0., 1.)
            controls['restoration_max_abs_error'] = max(controls['restoration_max_abs_error'],
                                                       (restored-reference).abs().max().item())
            if not torch.equal(restored, reference):
                raise RuntimeError('Model changed after restoration')
            print(f'{args.teacher}: {start + args.batch_size}/{args.n}; exact gates passed', flush=True)
    arrays = {key: np.concatenate(value) for key, value in saved.items()}
    arrays.update({key: np.stack([np.concatenate(batches) for batches in value]) for key, value in intervention.items()})
    with np.load(args.frequency_reference) as reference_file:
        calibration = reference_file['teacher_tokens']
    if calibration.shape == arrays['y'].shape and np.array_equal(calibration, arrays['y']):
        raise ValueError('Frequency reference must be independent of evaluation')
    arrays['frequency'] = np.bincount(calibration.reshape(-1), minlength=model.vocab_size)[arrays['y']]
    arrays['valid'] = ~np.isin(arrays['y'], special_ids)
    def summarize(delta):
        return group_summary(delta, arrays['commit'], arrays['confidence'], arrays['frequency'], arrays['valid'], transition + 1)
    for i, row in enumerate(rows):
        row['controls'] = row_controls[i]
        row['nll_damage'] = summarize(arrays['damage'][i])
        row['retention_loss'] = summarize(arrays['retention_loss'][i])
    primary = {}
    for oracle in (False, True):
        mode = 'oracle_whole_block_norm' if oracle else 'raw'
        primary[mode] = {}
        for metric in ('damage', 'retention_loss'):
            delta = primary_contrast(arrays[metric], rows, transition, neighbor, oracle)
            arrays[f'primary_{mode}_{metric}'] = delta
            primary[mode][metric] = summarize(delta)
    controls['all_exact_gates_passed'] = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    array_file = args.out.with_suffix('.npz')
    np.savez_compressed(array_file, **arrays)
    sources = [Path(__file__), Path(lens.__file__), Path(__file__).with_name('probe_transition.py'),
               Path(__file__).with_name('summarize_commit_retention.py'), args.frequency_reference]
    result = {'protocol': __doc__, 'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'normalization': 'recipient norm1/norm2, AdaLN shifts/scales/gates and all other weights fixed',
              'damage': 'candidate NLL minus original NLL for ORIGINAL final argmax; signed, unclipped',
              'retention_loss': '1 minus agreement with ORIGINAL final argmax',
              'groups': 'same original permanent commitment; transition depth vs adjacent depths; exclude source specials',
              'uncertainty': '5000 whole-sequence bootstrap resamples; fixed confidence quintiles/frequency bins; '
                             'conditional on checkpoint and calibration tokens; restricted overlap, no semantic mediation claim',
              'teacher': _checkpoint_metadata(Path(lens.CKPT_DIR) / args.teacher),
              'transition_slot': transition, 'transition_depth': transition + 1,
              'controls': controls, 'interventions': rows, 'primary': primary,
              'array_sha256': hashlib.sha256(array_file.read_bytes()).hexdigest(),
              'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              'runtime': {'seconds': time.monotonic() - started, 'slurm_job_id': os.environ['SLURM_JOB_ID'],
                          'torch': str(torch.__version__), 'device': torch.cuda.get_device_name()}}
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({'primary': primary, 'controls': controls, 'runtime': result['runtime']}, indent=2), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', choices=['FMLM-B-LM1B', 'FMLM-B-OWT'], required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--frequency-reference', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())


if __name__ == '__main__':
    main()
