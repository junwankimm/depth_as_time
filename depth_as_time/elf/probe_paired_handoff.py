"""Recover the two inputs needed to continue ELF's teacher, using frozen features.

Fixed teacher query indices refer to the logit-normal quantile grid, not uniform
fractions of time. Layer 3 means after three student blocks. Every source follows
the same train/validation/test protocol; test times and layers are never selected.
GPU collection, ridge fitting and continuation require a Slurm allocation.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probe_pipeline import restart_pair, sequence_summary  # noqa: E402
from probe_time_calibration import center_positions, checkpoint_metadata, sequence_splits  # noqa: E402


def pair_normalization(pair, train_ids, positions):
    """Full-position means, and one train RMS per half using only fitting tokens."""
    if pair.shape[-1] % 2:
        raise ValueError('paired target must contain two equal-dimensional states')
    mean = pair[train_ids].mean(axis=0, dtype=np.float64).astype(np.float32)
    sampled = pair[np.asarray(train_ids)[:, None], np.asarray(positions)[None, :]]
    residual = sampled.astype(np.float64) - mean[positions]
    halves = np.split(residual, 2, axis=-1)
    scales = np.array([max(float(np.sqrt(np.mean(x * x))), 1e-8) for x in halves])
    return mean, scales


def restore_pair(standardized, position_mean, scales):
    """Undo train scaling/centering at EVERY position before teacher continuation."""
    c = standardized.shape[-1] // 2
    scale_vector = np.repeat(np.asarray(scales), c)
    return (standardized * scale_vector + position_mean).astype(np.float32)


def select_lambda(validation_losses):
    losses = np.asarray(validation_losses)
    if losses.ndim != 1 or losses.size == 0 or not np.isfinite(losses).all():
        raise ValueError('validation losses must be a nonempty finite vector')
    return int(losses.argmin())


def padded_batch_indices(actual_size, configured_size):
    """Repeat the last real row to keep model inference shapes fixed; trim later."""
    if not 1 <= actual_size <= configured_size:
        raise ValueError('actual batch must be nonempty and no larger than configured batch')
    return np.minimum(np.arange(configured_size), actual_size - 1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--times', default='8,16,32')
    p.add_argument('--layers', default='0,3,12')
    p.add_argument('--lambdas', default='0.0001,0.001,0.01,0.1,1,10')
    p.add_argument('--feature_dim', type=int, default=None,
                   help='SMOKE ONLY: fixed Gaussian feature projection')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--w', type=float, default=2.5)
    p.add_argument('--out', required=True, help='new JSON output; existing files are refused')
    a = p.parse_args(argv)
    try:
        sequence_splits(a.n, a.seed)
        a.indices = sorted(set(int(v) for v in a.times.split(',') if v))
        a.layer_indices = sorted(set(int(v) for v in a.layers.split(',') if v))
        a.ridge_lambdas = [float(v) for v in a.lambdas.split(',')]
    except ValueError as exc:
        p.error(str(exc))
    if min(a.bs, a.tokens) < 1 or a.steps < 2:
        p.error('bs/tokens must be positive and steps at least 2')
    if not a.indices or any(k < 0 or k >= a.steps for k in a.indices):
        p.error('times must be nonempty teacher query indices in [0,steps)')
    if not a.layer_indices or any(k < 0 for k in a.layer_indices):
        p.error('layers must be nonempty nonnegative block counts')
    if not np.isfinite(a.w) or any(not np.isfinite(v) or v <= 0 for v in a.ridge_lambdas):
        p.error('w must be finite and lambdas finite/positive')
    if a.feature_dim is not None and a.feature_dim < 1:
        p.error('feature_dim must be positive')
    if Path(a.out).exists():
        p.error(f'refusing existing output: {a.out}')
    return a


def collect(a, torch, E):
    """Stream one teacher step at a time; retain required FULL positions on CPU."""
    torch.manual_seed(a.seed)
    student, teacher = E.load_elf(E.STUDENT), E.load_elf(E.TEACHER)
    if any(k > len(student.blocks) for k in a.layer_indices):
        raise ValueError('requested student layer exceeds its block count')
    if (student.cfg['max_length'] != teacher.cfg['max_length']
            or student.text_encoder_dim != teacher.text_encoder_dim):
        raise ValueError('student and teacher latent geometries differ')
    grid = E.pd_grid(teacher.cfg, a.steps, quantile=True)
    length = int(student.cfg['max_length'])
    generator = torch.Generator(device='cuda').manual_seed(a.seed)
    sources, targets, references = {}, {}, {}

    def append(store, key, tensor):
        # Inference filler is never retained as a training or evaluation sample.
        store.setdefault(key, []).append(tensor[:size].detach().float().cpu().numpy().copy())

    for start in range(0, a.n, a.bs):
        size = min(a.bs, a.n - start)
        z = E.noise(student, size, generator)
        if size < a.bs:
            indices = torch.as_tensor(padded_batch_indices(size, a.bs), device=z.device)
            z = z[indices]
        append(sources, 'noise', z)
        answer, hidden = E.one_step(student, z, a.w, return_hidden=True)
        append(sources, 'student/answer', answer)
        for layer in a.layer_indices:
            append(sources, f'student/layer_{layer}', hidden[layer])
        del hidden
        append(references, 'student_tokens', E.decode_latent(student, answer, a.w).argmax(-1))
        del answer
        prev = torch.zeros_like(z)
        for k in range(a.steps):
            # One-step trajectories keep only one GPU state alive. The helper
            # explicitly uses incoming prev, never the newly computed xhat_k.
            updated, trajectory = E.pd_ruler(teacher, z, grid[k:k + 2], a.w,
                                               x_prev0=prev, record=True)
            if k in a.indices:
                pair = restart_pair(trajectory, 0, prev)
                append(targets, k, torch.cat(pair, dim=-1))
                del pair
            prev = trajectory[0][2]
            z = updated
            del trajectory
        append(references, 'teacher_endpoint', z)
        append(references, 'teacher_tokens', E.decode_latent(teacher, z, a.w).argmax(-1))
        print(f'collected full positions for {start + size}/{a.n} sequences', flush=True)
    sources = {key: np.concatenate(value) for key, value in sources.items()}
    targets = {key: np.concatenate(value) for key, value in targets.items()}
    references = {key: np.concatenate(value) for key, value in references.items()}
    for key in ('teacher_tokens', 'student_tokens'):
        references[key] = references[key].astype(np.int64)
    references['student_endpoint'] = sources['student/answer']
    del student
    torch.cuda.empty_cache()
    metadata = {'checkpoints': {'student': checkpoint_metadata(E.STUDENT),
                                'teacher': checkpoint_metadata(E.TEACHER)},
                'sequence_length': length,
                'fit_positions': np.linspace(0, length - 1, min(a.tokens, length), dtype=int).tolist(),
                'grid': grid, 'sampled_times': [{'step': k, 't': grid[k]} for k in a.indices]}
    return sources, targets, references, teacher, metadata


def state_errors(actual, predicted, scales):
    """Raw full-state MSE plus equally weighted, train-scaled paired error."""
    c = actual.shape[-1] // 2
    diff = (np.asarray(actual, dtype=np.float64) - np.asarray(predicted, dtype=np.float64)) ** 2
    z = diff[..., :c].mean(axis=(1, 2))
    prev = diff[..., c:].mean(axis=(1, 2))
    return {'z_mse': sequence_summary(z), 'previous_xhat_mse': sequence_summary(prev),
            'standardized_pair_mse': sequence_summary(.5 * (z / scales[0] ** 2 + prev / scales[1] ** 2))}


def fit_source(raw, targets, splits, positions, lambdas, torch, projection=None):
    """One eigensolve per source, separate validation lambda per joint pair.

    A single scalar RMS per target half makes the joint validation criterion
    equally sensitive to both inputs. Mean removal is train-only at each token
    position; ridge uses only fixed fitting positions. Final reconstruction uses
    full-position means, including positions never used in the ridge objective.
    """
    source_mean = raw[splits['train']].mean(axis=0, dtype=np.float64).astype(np.float32)
    inputs = {}
    for split, ids in splits.items():
        x = raw[ids[:, None], np.asarray(positions)[None, :]] - source_mean[positions]
        if projection is not None:
            x = x @ projection
        inputs[split] = torch.as_tensor(x.reshape(-1, x.shape[-1]), device='cuda', dtype=torch.float64)
    train_x = inputs['train']
    gram = train_x.T @ train_x
    penalty_scale = torch.diagonal(gram).mean().clamp_min(1e-12)
    eigenvalues, vectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0.)
    fitted = {}
    for k, pair in targets.items():
        mean, scales = pair_normalization(pair, splits['train'], positions)
        c = pair.shape[-1] // 2
        scale_vector = np.repeat(scales, c)
        ys = {}
        for split, ids in splits.items():
            y = (pair[ids[:, None], np.asarray(positions)[None, :]] - mean[positions]) / scale_vector
            ys[split] = torch.as_tensor(y.reshape(-1, 2 * c), device='cuda', dtype=torch.float64)
        transformed = vectors.T @ (train_x.T @ ys['train'])
        losses, best_loss, best_weight = [], float('inf'), None
        for lam in lambdas:
            weight = vectors @ (transformed / (eigenvalues[:, None] + lam * penalty_scale))
            loss = float(((inputs['val'] @ weight - ys['val']) ** 2).mean().item())
            losses.append(loss)
            if loss < best_loss:
                best_loss, best_weight = loss, weight.clone()
        selected = select_lambda(losses)
        split_errors = {}
        for split, ids in splits.items():
            prediction = (inputs[split] @ best_weight).cpu().numpy().reshape(len(ids), len(positions), -1)
            restored = restore_pair(prediction, mean[positions], scales)
            actual = pair[ids[:, None], np.asarray(positions)[None, :]]
            split_errors[split] = state_errors(actual, restored, scales)
        fitted[k] = {'weight': best_weight.float(), 'target_mean': mean, 'scales': scales,
                     'report': {'lambda': float(lambdas[selected]), 'lambda_index': selected,
                                'validation_standardized_pair_mse_by_lambda': losses,
                                'target_train_rms': scales.tolist(),
                                'sampled_position_errors': split_errors}}
        print(f'fit paired target at query {k}, lambda={lambdas[selected]:g}', flush=True)
    return source_mean, fitted


def continuation(pair_batches, k, ids, reference, teacher, grid, a, torch, E):
    """Score every full sequence, retaining no vocabulary logits or trajectories."""
    values = {key: [] for key in ('teacher_agreement', 'student_agreement',
                                  'teacher_endpoint_mse', 'student_endpoint_mse',
                                  'teacher_endpoint_max_abs_diff')}
    for offset, pair in pair_batches:
        size = len(pair)
        selected = ids[offset:offset + size]
        padded_pair = pair[padded_batch_indices(size, a.bs)]
        pair_gpu = torch.as_tensor(padded_pair, dtype=torch.float32, device='cuda')
        z, prev = pair_gpu.chunk(2, dim=-1)
        endpoint, _ = E.pd_ruler(teacher, z, grid[k:], a.w, x_prev0=prev, record=False)
        # Decode the padded shape too, then exclude filler from every metric.
        token_ids = E.decode_latent(teacher, endpoint, a.w).argmax(-1)[:size].cpu().numpy()
        out = endpoint[:size].float().cpu().numpy()
        for name in ('teacher', 'student'):
            values[f'{name}_agreement'].extend((token_ids == reference[f'{name}_tokens'][selected]).mean(1).tolist())
            diff = out.astype(np.float64) - reference[f'{name}_endpoint'][selected]
            values[f'{name}_endpoint_mse'].extend((diff ** 2).mean((1, 2)).tolist())
            if name == 'teacher':
                values['teacher_endpoint_max_abs_diff'].extend(np.abs(diff).max((1, 2)).tolist())
    return {key: sequence_summary(value, a.seed) for key, value in values.items()}


def run(a, torch, E):
    sources, targets, reference, teacher, metadata = collect(a, torch, E)
    splits = sequence_splits(a.n, a.seed)
    test_ids = splits['test']
    positions, grid = metadata['fit_positions'], metadata['grid']
    report = {'schema_version': 1, 'args': vars(a), 'metadata': metadata,
              'split_sequence_ids': {key: value.tolist() for key, value in splits.items()},
              'split_sequence_counts': {key: len(value) for key, value in splits.items()},
              'protocol': {
                  'pair': '(z at query k, teacher prediction from query k-1); zero previous prediction only at k=0',
                  'centering': 'train sequence means at every position, restored for full-sequence continuation',
                  'ridge': 'joint map; CUDA float64 eigensolve; lambda times mean diagonal train Gram; zero centered intercept',
                  'target_scaling': 'one train RMS for z and one for previous xhat, using only fitting positions',
                  'selection': 'lambda per source/time by joint standardized validation MSE; no test/time/layer selection',
                  'layer_index': 'number of completed student denoising blocks; layer0 is input projection',
                  'time_index': 'query index in deterministic teacher quantile grid, not a uniform time fraction',
                  'continuation': 'full sequences, teacher denoiser and teacher decoder; all positions count equally',
                  'inference_batching': {
                      'configured_batch_size': a.bs,
                      'policy': 'repeat last real sequence to pad every partial model inference batch; trim before storing/scoring',
                      'reason': 'changing B2 to B1 changed bf16 results and amplified through teacher continuation in the smoke control',
                      'sequence_counts': 'padding never enters fitting, split IDs, or evaluation metrics'},
                  'agreement': 'argmax token agreement at all raw positions, no EOS masking; not text quality',
                  'comparison': 'hidden versus answer is relative linear recoverability, not conditional information beyond answer',
                  'feature_projection_smoke_only': a.feature_dim is not None},
              'reference_teacher_student': {
                  'agreement': sequence_summary((reference['teacher_tokens'][test_ids] == reference['student_tokens'][test_ids]).mean(1), a.seed),
                  'endpoint_mse': sequence_summary(((reference['teacher_endpoint'][test_ids].astype(np.float64)
                                                     - reference['student_endpoint'][test_ids]) ** 2).mean((1, 2)), a.seed)},
              'controls': {}, 'sources': {}}
    for k, pair in targets.items():
        controls = {}
        for name in ('exact_pair', 'exact_z_zero_previous'):
            def batches():
                for offset in range(0, len(test_ids), a.bs):
                    values = pair[test_ids[offset:offset + a.bs]].copy()
                    if name == 'exact_z_zero_previous':
                        values[..., values.shape[-1] // 2:] = 0.
                    yield offset, values
            controls[name] = continuation(batches(), k, test_ids, reference, teacher, grid, a, torch, E)
            if name == 'exact_pair':
                error = max(controls[name]['teacher_endpoint_max_abs_diff']['per_sequence'])
                agreement = controls[name]['teacher_agreement']['mean']
                if error > 1e-5 or agreement != 1.:
                    diagnostics = {'sequence_ids': test_ids.tolist(),
                                   'max_abs_errors': controls[name]['teacher_endpoint_max_abs_diff']['per_sequence'],
                                   'token_agreements': controls[name]['teacher_agreement']['per_sequence']}
                    raise RuntimeError(f'exact-pair gate failed at query {k}: max error {error}, '
                                       f'agreement {agreement}; per-sequence {diagnostics}')
        report['controls'][str(k)] = controls
        print(f'query {k}: exact pair gate passed, zero previous agreement '
              f"{controls['exact_z_zero_previous']['teacher_agreement']['mean']:.4f}", flush=True)
    rng = np.random.default_rng(a.seed + 1103)
    projections = {}
    for source_name, raw in sources.items():
        dim = raw.shape[-1]
        projection = None
        if a.feature_dim is not None and a.feature_dim < dim:
            if dim not in projections:
                projections[dim] = (rng.standard_normal((dim, a.feature_dim)) / np.sqrt(a.feature_dim)).astype(np.float32)
            projection = projections[dim]
        source_mean, fitted = fit_source(raw, targets, splits, positions, a.ridge_lambdas, torch, projection)
        rows = {}
        for k, fit in fitted.items():
            pair_predictions = []
            for offset in range(0, len(test_ids), a.bs):
                ids = test_ids[offset:offset + a.bs]
                x = raw[ids] - source_mean
                if projection is not None:
                    x = x @ projection
                pred = (torch.as_tensor(x, device='cuda') @ fit['weight']).cpu().numpy()
                pair_predictions.append(restore_pair(pred, fit['target_mean'], fit['scales']))
            prediction = np.concatenate(pair_predictions)
            row = fit['report']
            row['full_sequence_test_errors'] = state_errors(targets[k][test_ids], prediction, fit['scales'])
            row['continuation'] = continuation(((offset, prediction[offset:offset + a.bs])
                                                for offset in range(0, len(test_ids), a.bs)),
                                               k, test_ids, reference, teacher, grid, a, torch, E)
            rows[str(k)] = row
            print(f"continued {source_name}, query {k}: teacher agreement "
                  f"{row['continuation']['teacher_agreement']['mean']:.4f}", flush=True)
        report['sources'][source_name] = {'raw_feature_dim': dim,
                                         'feature_dim': dim if projection is None else a.feature_dim,
                                         'fits': rows}
        del fitted
    # Matched, paired per-sequence differences with no winner/time selection.
    answer = report['sources']['student/answer']['fits']
    report['relative_to_answer'] = {}
    for name, source in report['sources'].items():
        if name == 'student/answer':
            continue
        report['relative_to_answer'][name] = {}
        for k, row in source['fits'].items():
            gains = {}
            for metric in ('teacher_agreement', 'student_agreement', 'teacher_endpoint_mse'):
                diff = np.asarray(row['continuation'][metric]['per_sequence']) - np.asarray(answer[k]['continuation'][metric]['per_sequence'])
                gains[metric + '_source_minus_answer'] = sequence_summary(diff, a.seed)
            report['relative_to_answer'][name][k] = gains
    report['exact_pair_gate'] = {'passed': True, 'max_abs_tolerance': 1e-5,
                                 'required_teacher_token_agreement': 1.}
    return report


def main(argv=None):
    a = parse_args(argv)
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU probes and ridge fits must run inside Slurm (SLURM_JOB_ID missing)')
    import torch
    import elf_common as E
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for collection, ridge fitting and continuation')
    start = time.time()
    with torch.inference_mode():
        report = run(a, torch, E)
    report['runtime_seconds'] = time.time() - start
    report['runtime'] = {'torch': torch.__version__, 'numpy': np.__version__,
                         'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(),
                         'slurm_job_id': os.environ['SLURM_JOB_ID']}
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f'wrote {path}', flush=True)


if __name__ == '__main__':
    main()
