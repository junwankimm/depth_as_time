"""Frozen toy component interventions; all slots, independently selected transition.

Reuses the real-FMLM substitution and oracle norm-matching implementation. The
existing independent/joint datasets are NOT exactly marginal matched. This is
a diagnostic/falsification control, not a causal estimate of dependence.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def transition_slot(agreement):
    values = np.asarray(agreement, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Need finite native-head agreement at input and every block')
    return int(np.argmax(np.diff(values)))


def contrast_donors(depth, transition):
    if transition <= 0 or transition >= depth - 1:
        return None
    return [d for d in range(depth) if d not in (transition - 1, transition, transition + 1)]


def transition_contrast(rows, depth, transition):
    donors = contrast_donors(depth, transition)
    if not donors:
        return {'available': False, 'reason': 'Native transition is at a boundary; two neighbors unavailable'}
    lookup = {(r['recipient'], r['donor'], r['component']): np.asarray(r['token_agreement'])
              for r in rows if r['oracle_norm_matching']}
    gaps = {}
    for recipient in (transition - 1, transition, transition + 1):
        gaps[recipient] = np.mean([lookup[recipient, d, 'attention'] - lookup[recipient, d, 'mlp']
                                  for d in donors], axis=0)
    delta = gaps[transition] - (gaps[transition - 1] + gaps[transition + 1]) / 2
    rng = np.random.default_rng(917)
    boot = delta[rng.integers(0, len(delta), (2000, len(delta)))].mean(1)
    return {'available': True, 'donors': donors, 'per_sequence': delta.tolist(),
            'mean': float(delta.mean()), 'sequence_bootstrap_95ci': np.quantile(boot, [.025, .975]).tolist(),
            'definition': '(attention-minus-MLP agreement at transition) minus mean of two neighbors; '
                          'oracle norm matching; common donors exclude all three recipient slots'}


def marginal_summary(sequences, vocab):
    seq = np.asarray(sequences)
    p = np.stack([np.bincount(seq[:, i], minlength=vocab) / len(seq) for i in range(seq.shape[1])])
    entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(-1)
    return {'probabilities': p.tolist(), 'entropy': entropy.tolist(), 'mean_entropy': float(entropy.mean())}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tags', default='dep_c1,dep_c8,dep_c1_s1,dep_c8_s1,dep_c1_s2,dep_c8_s2,dep_c1_b16,dep_c8_b16')
    p.add_argument('--n-calibration', type=int, default=512)
    p.add_argument('--n-samples', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--seed', type=int, default=71)
    p.add_argument('--checkpoint-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'results/toy_sweep')
    p.add_argument('--out', type=Path, required=True)
    return p.parse_args()


def run_checkpoint(args, tag, output):
    import torch
    import toy
    import toy_sweep
    import lens
    import probe_transition as intervention
    base = Path(__file__).resolve().parents[1]
    checkpoint = args.checkpoint_dir / (tag + '_fmlm.pt')
    historical = json.loads((args.checkpoint_dir / (tag + '.json')).read_text())
    cfg = argparse.Namespace(**historical['args'])
    length, vocab, chunk, modes = toy_sweep.CONFIGS[historical['config']]
    cfg.length = length
    model = toy.make_dit(cfg, vocab, 'fmlm')
    model.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True))
    model.eval()
    depth = len(model.blocks)
    if 'codebook' in historical:
        from matched_prior import MatchedCategoricalPrior
        prior = MatchedCategoricalPrior(historical['codebook'], vocab, historical['coupling'])
        marginals = {'probabilities': prior.marginals().tolist(),
                     'entropy': (-(prior.marginals() * np.log(np.maximum(prior.marginals(), 1e-30))).sum(-1)).tolist()}
        marginals['mean_entropy'] = float(np.mean(marginals['entropy']))
        matched = True
    else:
        seqs = toy_sweep.make_sequences(length, vocab, chunk, modes, cfg.seed)
        marginals = marginal_summary(seqs, vocab)
        matched = False
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    calibration_sum = np.zeros(depth + 1)
    calibration_tokens = 0
    native_max_error = 0.0
    with torch.no_grad():
        for start, stop in intervention.batch_ranges(args.n_calibration, args.batch_size):
            z = torch.randn(stop - start, length, vocab, device='cuda', generator=generator)
            logps, _, _ = lens.layer_logprobs(model, z, 0.0, 1.0)
            ordinary = lens.model_logprobs(model, z, 0.0, 1.0)
            native_max_error = max(native_max_error, (ordinary - logps[-1]).abs().max().item())
            if not torch.equal(ordinary, logps[-1]):
                raise RuntimeError('Native final lens does not exactly match ordinary forward')
            final = ordinary.argmax(-1)
            calibration_sum += np.array([(lp.argmax(-1) == final).sum().item() for lp in logps])
            calibration_tokens += final.numel()
    curve = calibration_sum / calibration_tokens
    transition = transition_slot(curve)
    print(f'{tag}: preintervention native transition slot={transition}; agreement={curve.round(3).tolist()}', flush=True)
    rows = [{'recipient': r, 'donor': d, 'component': component, 'oracle_norm_matching': oracle,
             'token_agreement': [], 'kl_reference_to_intervention': [], 'identity_max_abs_error': 0.0,
             'max_recipient_input_difference': 0.0, 'max_sequence_mean_update_norm_error': 0.0,
             'unmatchable_tokens': 0}
            for r in range(depth) for d in range(depth)
            for component in ('attention', 'mlp') for oracle in (False, True)]
    # Independent stream: transition selection never sees intervention evaluation inputs.
    generator.manual_seed(args.seed + 100000)
    evaluation_curve = np.zeros(depth + 1)
    with torch.no_grad():
        for start, stop in intervention.batch_ranges(args.n_samples, args.batch_size):
            z = torch.randn(stop - start, length, vocab, device='cuda', generator=generator)
            with ExitStack() as stack:
                captures = {i: stack.enter_context(intervention.capture_block(model.blocks[i])) for i in range(depth)}
                logps, _, _ = lens.layer_logprobs(model, z, 0.0, 1.0)
                reference = logps[-1]
            reference_io = {i: intervention._one_capture(c) for i, c in captures.items()}
            final = reference.argmax(-1)
            evaluation_curve += np.array([(lp.argmax(-1) == final).sum().item() for lp in logps])
            for row in rows:
                recipient, donor = row['recipient'], row['donor']
                original = reference_io[recipient]
                norm = (original['output'].float() - original['input'].float()).norm(dim=-1, keepdim=True)
                with intervention.substitute_block(model, recipient, donor, row['component']) as replacement:
                    with ExitStack() as stack:
                        observed = None
                        if row['oracle_norm_matching']:
                            observed = stack.enter_context(intervention.oracle_norm_hook(replacement, norm, identity=recipient == donor))
                        captured = stack.enter_context(intervention.capture_block(replacement))
                        candidate = lens.model_logprobs(model, z, 0.0, 1.0)
                actual = intervention._one_capture(captured)
                raw = observed['raw_output'] if observed is not None else actual['output']
                diagnostics = intervention._residual_statistics(original, actual, raw)
                kl, agreement = intervention.sequence_metrics(reference, candidate, exp=torch.exp)
                if not torch.isfinite(kl).all():
                    raise RuntimeError('Nonfinite intervention KL')
                row['token_agreement'].extend(agreement.cpu().tolist())
                row['kl_reference_to_intervention'].extend(kl.cpu().tolist())
                row['max_recipient_input_difference'] = max(row['max_recipient_input_difference'], max(diagnostics['max_abs_recipient_input_difference']))
                row['max_sequence_mean_update_norm_error'] = max(row['max_sequence_mean_update_norm_error'], max(diagnostics['mean_absolute_update_norm_error']))
                row['unmatchable_tokens'] += sum(diagnostics['unmatchable_nonzero_target_tokens'])
                if recipient == donor:
                    error = (candidate - reference).abs().max().item()
                    row['identity_max_abs_error'] = max(row['identity_max_abs_error'], error)
                    if not torch.equal(candidate, reference):
                        raise RuntimeError(f'Nonexact self control: {tag} {recipient} {row["component"]} oracle={row["oracle_norm_matching"]} error={error}')
            print(f'{tag}: intervention sequences {stop}/{args.n_samples}', flush=True)
    slot_summaries = []
    for recipient in range(depth):
        record = {'recipient': recipient}
        for component in ('attention', 'mlp'):
            for oracle in (False, True):
                selected = [r for r in rows if r['recipient'] == recipient and r['donor'] != recipient
                            and r['component'] == component and r['oracle_norm_matching'] == oracle]
                prefix = component + ('_norm_matched' if oracle else '_raw')
                record[prefix + '_agreement'] = float(np.mean([r['token_agreement'] for r in selected]))
                record[prefix + '_kl'] = float(np.mean([r['kl_reference_to_intervention'] for r in selected]))
        slot_summaries.append(record)
    result = {'status': 'complete', 'tag': tag, 'depth': depth, 'checkpoint': str(checkpoint),
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'historical_endpoint_agreement_exact': historical.get('endpoint_agree_exact'),
              'historical_metric_note': 'From original toy_sweep evaluation, not remeasured in this probe',
              'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              'checkpoint_training_args': historical['args'], 'marginals': marginals,
              'calibration_agreement': curve.tolist(), 'transition_slot': transition,
              'evaluation_agreement': (evaluation_curve / (args.n_samples * length)).tolist(),
              'transition_selected_before_interventions': True, 'native_final_max_error': native_max_error,
              'all_identity_controls_exact': True, 'all_slots': slot_summaries,
              'transition_contrast': transition_contrast(rows, depth, transition), 'interventions': rows,
              'limitations': [('Joint/product datasets have exactly matched marginals' if matched else
                              'Existing c1/c8 datasets are not exactly marginal matched'),
                             'Seed changes both training and random toy dataset',
                             'Native readout is not a calibrated semantic or teacher-time clock',
                             'Sequence bootstrap is conditional on checkpoint and fixed donors']}
    intervention.write_result(output, result)
    return result


def main():
    args = parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU probe requires Slurm')
    if min(args.n_samples, args.n_calibration, args.batch_size) <= 0:
        raise ValueError('Sample and batch sizes must be positive')
    tags = args.tags.split(',')
    if len(tags) != len(set(tags)):
        raise ValueError('Duplicate checkpoint tags')
    args.out.mkdir(parents=True, exist_ok=True)
    destinations = [args.out / (tag + '.json') for tag in tags]
    if any(p.exists() for p in destinations) or (args.out / 'summary.json').exists():
        raise FileExistsError('Refusing to overwrite specificity outputs')
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    import torch
    import probe_transition as intervention
    if not torch.cuda.is_available():
        raise RuntimeError('GPU probe requires CUDA')
    sources = [Path(__file__), here.parent / 'probe_transition.py', here.parent / 'lens.py',
               here / 'toy.py', here / 'toy_sweep.py']
    archive = args.out / 'sources'
    archive.mkdir()
    manifest = {}
    for source in sources:
        data = source.read_bytes()
        (archive / source.name).write_bytes(data)
        manifest[str(source)] = hashlib.sha256(data).hexdigest()
    summary = {'job_id': os.environ['SLURM_JOB_ID'], 'source_sha256': manifest,
               'torch_version': str(torch.__version__), 'device': torch.cuda.get_device_name(), 'models': []}
    started = time.monotonic()
    for tag, destination in zip(tags, destinations):
        tick = time.monotonic()
        result = run_checkpoint(args, tag, destination)
        summary['models'].append({k: result[k] for k in ('tag', 'depth', 'transition_slot', 'all_slots',
                                  'transition_contrast', 'calibration_agreement', 'marginals')})
        print(f'{tag}: complete in {time.monotonic() - tick:.1f}s; contrast={result["transition_contrast"].get("mean")}', flush=True)
    summary['seconds'] = time.monotonic() - started
    intervention.write_result(args.out / 'summary.json', summary)
    (args.out / 'SUCCESS').write_text('All checkpoint probes and exact controls passed.\n')


if __name__ == '__main__':
    main()
