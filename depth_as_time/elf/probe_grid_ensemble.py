"""Calibrate ELF depth against single versus ensemble random-PD query ranks.

Ranks index queries, NOT common physical times. Full-dimensional ridge uses the
existing sequence-disjoint, train-position-centered calibration instrument.
Only model collection and ridge fitting require Torch, inside Slurm.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_time_calibration as C


def describe_ranks(grids, ranks):
    g = np.asarray(grids, dtype=np.float64)
    if g.ndim != 2 or any(k < 0 or k >= g.shape[1] - 1 for k in ranks):
        raise ValueError('ranks must refer to queries, not the endpoint boundary')
    return [{'rank': k, 'actual_query_times': g[:, k].tolist(),
             'mean_t': float(g[:, k].mean()), 'std_t': float(g[:, k].std()),
             'min_t': float(g[:, k].min()), 'max_t': float(g[:, k].max())}
            for k in ranks]


def distance(target, prediction):
    y, p = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 3:
        raise ValueError('expected equal sequence x position x dimension arrays')
    yf, pf = y.reshape(len(y), -1), p.reshape(len(p), -1)
    mse = np.square(yf - pf).mean(1)
    cosine = (yf * pf).sum(1) / np.maximum(np.linalg.norm(yf, axis=1) * np.linalg.norm(pf, axis=1), 1e-12)
    return {'mse': float(mse.mean()), 'cosine': float(cosine.mean()),
            'target_rms': float(np.sqrt(np.square(y).mean())),
            'prediction_rms': float(np.sqrt(np.square(p).mean())),
            'per_sequence_mse': mse.tolist(), 'per_sequence_cosine': cosine.tolist()}


def endpoint_controls(endpoints, answer, ids):
    """No fit or shared-grid overlap in the independent reliability comparisons."""
    z = np.asarray(endpoints, dtype=np.float64)[:, ids]
    if z.shape[0] < 4 or z.shape[0] % 2:
        raise ValueError('use an even number of at least four independent grids')
    half = len(z) // 2
    counts = sorted(set([1, 2, half, len(z)]))
    return {'sequence_ids': list(map(int, ids)), 'half_a_grid_ids': list(range(half)),
            'half_b_grid_ids': list(range(half, len(z))),
            'first_vs_leave_one_out': distance(z[1:].mean(0), z[0]),
            'half_a_vs_half_b': distance(z[half:].mean(0), z[:half].mean(0)),
            'student_vs_prefix_mean': {str(r): distance(z[:r].mean(0), answer[ids]) for r in counts},
            'grid_variance_per_dimension': float(z.var(0, ddof=1).mean()),
            'note': 'raw latent distances at the same selected positions; no fitted rescaling; '
                    'sequence uncertainty is conditional on this shared finite grid set'}


def conditional_sources(sources, splits, seed, layers=(3, 12)):
    """Answer + hidden and equal-dimensional shuffled controls, no held-out fit."""
    rng = np.random.default_rng(seed + 9181)
    mapping = np.arange(len(sources['student/answer']))
    for ids in splits.values():
        order = rng.permutation(ids)
        if len(order) < 2:
            raise ValueError('each split needs >=2 sequences for a derangement')
        mapping[order] = np.roll(order, 1)
    rms = {}

    def scaled(name):
        x, _ = C.center_positions(sources[name], splits['train'])
        rms[name] = max(float(np.sqrt(np.square(x[splits['train']], dtype=np.float64).mean())), 1e-12)
        return x / rms[name]

    answer = scaled('student/answer')
    combined = {}
    for layer in layers:
        hidden = scaled(f'student/layer_{layer}')
        combined[f'conditional/layer_{layer}'] = np.concatenate([answer, hidden], axis=-1)
        combined[f'conditional/shuffled_layer_{layer}'] = np.concatenate([answer, hidden[mapping]], axis=-1)
    for baseline, name in [('input', 'student/layer_0'), ('noise', 'noise')]:
        combined[f'conditional/{baseline}'] = np.concatenate([answer, scaled(name)], axis=-1)
    return combined, {'training_rms': rms, 'shuffle_sequence_ids': {k: mapping[v].tolist() for k, v in splits.items()},
                      'layers': list(layers),
                      'scaling': 'each feature block: train-only per-position centering then one train RMS',
                      'capacity_control': 'same dimensions; whole hidden sequences deranged separately within each split',
                      'input_controls': 'answer+student h0 (same added dimensions as hidden) and answer+raw noise',
                      'interpretation': 'conditional linear predictivity beyond the answer; not causal trajectory replay'}


def save_features(out, sources, targets, endpoints, splits, metadata):
    """Uncompressed, memory-mappable arrays for additional linear CPU analyses."""
    directory = Path(str(out) + '.features')
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {'split_sequence_ids': {k: v.tolist() for k, v in splits.items()},
                'positions': metadata['positions'], 'grids': metadata['grids'],
                'checkpoints': metadata['checkpoints'], 'arrays': [],
                'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [Path(__file__), Path(C.__file__), Path(__file__).with_name('elf_common.py')]}}
    arrays = [('source', k, v) for k, v in sources.items() if k.startswith('student/') or k == 'noise']
    arrays += [('target', k, v) for k, v in targets.items()]
    arrays += [('endpoint', 'per_grid', endpoints)]
    for namespace, name, values in arrays:
        path = directory / (namespace + '__' + name.replace('/', '__') + '.npy')
        with path.open('xb') as f:
            np.save(f, values, allow_pickle=False)
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        manifest['arrays'].append({'namespace': namespace, 'name': name, 'file': path.name,
                                   'shape': list(values.shape), 'dtype': str(values.dtype),
                                   'bytes': path.stat().st_size, 'sha256': digest.hexdigest()})
    with (directory / 'manifest.json').open('x') as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    return {'directory': str(directory), 'manifest': str(directory / 'manifest.json'),
            'bytes': sum(row['bytes'] for row in manifest['arrays'])}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--R', type=int, default=8)
    p.add_argument('--teacher_steps', type=int, default=64)
    p.add_argument('--fractions', default='0,0.125,0.25,0.375,0.5,0.625,0.75,0.875,1')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--w', type=float, default=2.5)
    p.add_argument('--lambdas', default='0.0001,0.001,0.01,0.1,1,10')
    p.add_argument('--out', required=True)
    p.add_argument('--save-features', action='store_true', help='save student features, targets and endpoints as .npy sidecars')
    a = p.parse_args(argv)
    C.sequence_splits(a.n, a.seed)
    if a.R < 4 or a.R % 2 or min(a.bs, a.tokens) < 1:
        p.error('R must be even and >=4; bs and tokens must be positive')
    a.ranks = C.time_indices(a.teacher_steps, fractions=a.fractions)
    a.ridge_lambdas = [float(x) for x in a.lambdas.split(',')]
    if not a.ridge_lambdas or any(not np.isfinite(x) or x <= 0 for x in a.ridge_lambdas):
        p.error('ridge lambdas must be positive and finite')
    return a


def collect(a, torch):
    import elf_common as E
    torch.manual_seed(a.seed)
    student, teacher = E.load_elf(E.STUDENT), E.load_elf(E.TEACHER)
    if student.cfg['max_length'] != teacher.cfg['max_length'] or student.text_encoder_dim != teacher.text_encoder_dim:
        raise ValueError('student/teacher latent geometry differs')
    length = student.cfg['max_length']
    positions = np.linspace(0, length - 1, min(a.tokens, length), dtype=int).tolist()
    gcpu = torch.Generator().manual_seed(a.seed + 100)
    grids = [E.pd_grid(teacher.cfg, a.teacher_steps, generator=gcpu) for _ in range(a.R)]
    generator = torch.Generator(device='cuda').manual_seed(a.seed)
    sources, targets, endpoints = {}, {}, []
    exact = {'student_wrapper_max_abs': 0., 'normalized_ensemble_head_max_abs': 0.,
             'teacher_pd_endpoint_max_abs': 0.}

    def cpu(x):
        return x[:, positions].detach().float().cpu().numpy().copy()

    def append(store, key, value):
        store.setdefault(key, []).append(value)

    for start in range(0, a.n, a.bs):
        n = min(a.bs, a.n - start)
        z0 = E.noise(student, n, generator)
        answer, hs = E.one_step(student, z0, a.w, return_hidden=True)
        for i, h in enumerate(hs):
            append(sources, f'student/layer_{i}', cpu(h))
        append(sources, 'noise', cpu(z0))
        append(sources, 'student/answer', cpu(answer))
        append(targets, 'student_answer', cpu(answer))
        del hs
        if start == 0:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                direct, _ = student(torch.cat([z0, torch.zeros_like(z0)], -1),
                                    torch.zeros(n, device='cuda'),
                                    self_cond_cfg_scale=torch.full((n,), a.w, device='cuda'),
                                    decoder_step_active=False)
            exact['student_wrapper_max_abs'] = float((answer - direct).abs().max())
        rank_x, rank_h, ends = {k: [] for k in a.ranks}, {k: [] for k in a.ranks}, []
        for r, grid in enumerate(grids):
            z, prev = z0, torch.zeros_like(z0)
            for k in range(a.teacher_steps):
                xhat, _, hs = E.run_blocks(teacher, torch.cat([z, prev], -1),
                    torch.full((n,), grid[k], device='cuda'), torch.full((n,), a.w, device='cuda'),
                    return_hidden=k in rank_x)
                if k in rank_x:
                    rank_x[k].append(cpu(xhat))
                    rank_h[k].append(cpu(teacher.final_layer.norm_final(hs[-1])))
                z = z + (grid[k + 1] - grid[k]) * (xhat - z) / max(1. - grid[k], teacher.cfg['t_eps'])
                prev = xhat
                del hs
            ends.append(cpu(z))
            if start == 0 and r == 0:
                reference, _ = E.pd_ruler(teacher, z0, grid, a.w, record=False)
                exact['teacher_pd_endpoint_max_abs'] = float((reference - z).abs().max())
        endpoints.append(np.stack(ends, axis=0))
        for k in a.ranks:
            for kind, reduce in [('single', lambda v: v[0]), ('ensemble', lambda v: np.mean(v, axis=0))]:
                x, h = reduce(rank_x[k]), reduce(rank_h[k])
                append(targets, f'{kind}/rank_{k}', x)
                append(sources, f'teacher_normalized/{kind}/rank_{k}', h)
                if kind == 'ensemble':
                    native = teacher.final_layer.linear(torch.as_tensor(h, device='cuda')).cpu().numpy()
                    exact['normalized_ensemble_head_max_abs'] = max(exact['normalized_ensemble_head_max_abs'],
                                                                   float(np.abs(native - x).max()))
        append(targets, 'single/endpoint', ends[0])
        append(targets, 'ensemble/endpoint', np.mean(ends, axis=0))
        print(f'collected {start + n}/{a.n}; R={a.R}', flush=True)
    # Exact wrapper/path comparisons preserve the original collection batch shape.
    if exact['student_wrapper_max_abs'] > 1e-6 or exact['teacher_pd_endpoint_max_abs'] > 1e-6:
        raise RuntimeError(f'wrapper/path control failed: {exact}')
    if exact['normalized_ensemble_head_max_abs'] > 1e-4:
        raise RuntimeError(f'normalized affine-head control failed: {exact}')
    metadata = {'checkpoints': {'student': C.checkpoint_metadata(E.STUDENT), 'teacher': C.checkpoint_metadata(E.TEACHER)},
                'positions': positions, 'sequence_length': length, 'grids': grids,
                'ranks': describe_ranks(grids, a.ranks), 'exact_controls': exact,
                'grid_sampling': 'R independent random PD grids shared across all sequences; seed+100 CPU generator',
                'head': 'linear(norm_final(h)); average normalized h, not raw h',
                'endpoint': 'actual PD Euler z1, separate from final query xhat due to denominator clamp'}
    del student, teacher
    torch.cuda.empty_cache()
    return ({k: np.concatenate(v) for k, v in sources.items()},
            {k: np.concatenate(v) for k, v in targets.items()}, np.concatenate(endpoints, axis=1), metadata)


def run(a, torch):
    sources, targets, endpoints, metadata = collect(a, torch)
    splits = C.sequence_splits(a.n, a.seed)
    cached = save_features(a.out, sources, targets, endpoints, splits, metadata) if a.save_features else None
    conditional, conditional_meta = conditional_sources(sources, splits, a.seed)
    sources.update(conditional)
    centered = {k: C.center_positions(v, splits['train'])[0] for k, v in targets.items()}
    report = {'schema_version': 2, 'args': vars(a), 'metadata': metadata, 'feature_cache': cached,
              'split_sequence_ids': {k: v.tolist() for k, v in splits.items()},
              'protocol': {'ridge': 'full raw dimensions, CUDA float64, train-only position centering; existing fit_source',
                           'selection': 'lambda per target and peak rank separately per target family on validation only',
                           'rank_is_not_time': True, 'endpoint_excluded_from_rank_selection': True,
                           'test_r2_comparison': 'noise removal can increase R2 without revealing depth-time traversal',
                           'native_identity': 'algebraic control; teacher held-out known-rank confusion validates ruler',
                           'conditional_information': 'linear answer+hidden comparison with shuffled added-feature control'},
              'conditional_protocol': conditional_meta,
              'endpoint_controls': endpoint_controls(endpoints, targets['student_answer'], splits['test']),
              'sources': {}, 'native_target_confusion': {}}
    # Same-target sources measure learnable cross-rank ambiguity beyond direct similarity.
    for kind in ['single', 'ensemble']:
        for k in a.ranks:
            sources[f'teacher_target/{kind}/rank_{k}'] = targets[f'{kind}/rank_{k}']
    for name, raw in sources.items():
        x, _ = C.center_positions(raw, splits['train'])
        fits = C.fit_source(x, centered, splits, a.ridge_lambdas, torch)
        selections = {}
        for kind in ['single', 'ensemble']:
            keys = [f'{kind}/rank_{k}' for k in a.ranks]
            val = [fits[k]['validation_r2'] for k in keys]
            _, chosen = C.validation_choices(np.asarray(val)[None, :])
            selections[kind] = {'validation_selected_rank': a.ranks[chosen],
                                'test_r2_at_selected_rank': fits[keys[chosen]]['r2'],
                                'validation_r2_by_rank': val, 'test_r2_by_rank': [fits[k]['r2'] for k in keys]}
        report['sources'][name] = {'feature_dim': raw.shape[-1], 'fits': fits, 'selection': selections}
        print(f'fitted {name}; selected ranks ' + str({k: v['validation_selected_rank'] for k, v in selections.items()}), flush=True)
    report['conditional_comparisons'] = {}
    for layer in conditional_meta['layers']:
        fitted = report['sources'][f'conditional/layer_{layer}']['fits']
        shuffled = report['sources'][f'conditional/shuffled_layer_{layer}']['fits']
        answer = report['sources']['student/answer']['fits']
        input_fits = report['sources']['conditional/input']['fits']
        noise_fits = report['sources']['conditional/noise']['fits']
        report['conditional_comparisons'][str(layer)] = {}
        for target in targets:
            delta_answer = np.asarray(answer[target]['per_sequence_sse']) - np.asarray(fitted[target]['per_sequence_sse'])
            delta_shuffle = np.asarray(shuffled[target]['per_sequence_sse']) - np.asarray(fitted[target]['per_sequence_sse'])
            report['conditional_comparisons'][str(layer)][target] = {
                'delta_r2_vs_answer': fitted[target]['r2'] - answer[target]['r2'],
                'delta_r2_vs_shuffled': fitted[target]['r2'] - shuffled[target]['r2'],
                'per_sequence_sse_reduction_vs_answer': delta_answer.tolist(),
                'per_sequence_sse_reduction_vs_shuffled': delta_shuffle.tolist(),
                'positive_means': 'lower held-out error with true added hidden features',
            }
            for baseline, reference in [('input', input_fits), ('noise', noise_fits)]:
                result = report['conditional_comparisons'][str(layer)][target]
                result[f'delta_r2_vs_{baseline}'] = fitted[target]['r2'] - reference[target]['r2']
                result[f'per_sequence_sse_reduction_vs_{baseline}'] = (
                    np.asarray(reference[target]['per_sequence_sse']) - np.asarray(fitted[target]['per_sequence_sse'])).tolist()
    ids = splits['test']
    for kind in ['single', 'ensemble']:
        keys = [f'{kind}/rank_{k}' for k in a.ranks]
        report['native_target_confusion'][kind] = {
            source: {target: C.score_predictions(centered[target][ids], centered[source][ids]) for target in keys}
            for source in keys}
    return report


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f'refusing existing output: {out}')
    if a.save_features and Path(str(out) + '.features').exists():
        raise FileExistsError(f'refusing existing feature cache for {out}')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU computation requires a Slurm allocation')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    # NGC defaults to "high"/TF32. Its rounded matrix products are not affine
    # to the accuracy needed by the averaged-normalized-hidden head control.
    # Diagnostic 222417: float64 disagreement 0.00252 -> 0.00000489, without
    # relaxing the 1e-4 gate. Transformer blocks retain their existing bf16 path.
    torch.set_float32_matmul_precision('highest')
    started = time.time()
    with torch.inference_mode():
        report = run(a, torch)
    report['runtime'] = {'seconds': time.time() - started, 'torch': torch.__version__,
                         'device': torch.cuda.get_device_name(), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
                         'float32_matmul_precision': torch.get_float32_matmul_precision(),
                         'allow_tf32': torch.backends.cuda.matmul.allow_tf32}
    report['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [Path(__file__), Path(C.__file__), Path(__file__).with_name('elf_common.py')]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
