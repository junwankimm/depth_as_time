"""Held-out time calibration for frozen ELF/FMLM students.

Run GPU collection/fits ONLY inside a Slurm allocation. CPU imports and helper
unit tests do not import Torch or load models. Examples (inside that allocation):

  python depth_as_time/probe_time_calibration.py --model elf --n 12 --tokens 8 \
      --feature_dim 16 --fractions 0,0.5,1 --out results/audit/elf_smoke.json
  python depth_as_time/probe_time_calibration.py --model lm1b --n 64 --tokens 32 \
      --out results/audit/lm1b_pilot.json

The same train-only position centering, ridge regularization, validation-only
selection and independent test scoring applies to every feature/target pair.
ELF targets are teacher xhat (512). FMLM targets are the teacher's final
pre-head LayerNorm hidden (768), not a 50k-vocabulary distribution. This is an
explicitly different instrument: absolute R2 must NOT be compared across families.
A broad known-time confusion matrix diagnoses an ambiguous ruler, not a clock.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def sequence_splits(n, seed):
    """Split whole sequences, with >=2 sequences in each held-out partition."""
    if n < 8:
        raise ValueError('--n must be at least 8 (whole-sequence train/val/test)')
    order = np.random.default_rng(seed).permutation(n)
    n_train = min(int(n * 5 / 8), n - 4)
    n_val = max(2, (n - n_train) // 2)
    return {'train': order[:n_train], 'val': order[n_train:n_train + n_val],
            'test': order[n_train + n_val:]}


def add_target_sources(sources, targets, indices):
    """Expose target-to-target ridge inputs, distinct from raw teacher hiddens.

    Keep references to the already collected arrays; collection memory does not
    grow. Every source follows the same centering/ridge/held-out selection path.
    These rows test learnable cross-time relations, whereas the native matrix
    measures direct target similarity only.
    """
    result = dict(sources)
    for k in indices:
        result[f'teacher_target/step_{k}'] = targets[f'teacher/step_{k}']
    return result


def center_positions(values, train_ids):
    """Center N x P x ... arrays using train sequence means at fixed positions."""
    x = np.asarray(values)
    ids = np.asarray(train_ids, dtype=int)
    if x.ndim < 3 or ids.size == 0:
        raise ValueError('expected sequence x position x feature and nonempty train IDs')
    mean = x[ids].mean(axis=0, dtype=np.float64).astype(x.dtype)
    return x - mean[None], mean


def score_predictions(target, prediction, eps=1e-12):
    """Variance-weighted R2 and sequence errors; SST uses the held-out token mean.

    Constant targets: R2=1 for exact predictions, otherwise 0. The flag makes
    this finite convention visible; it is not evidence of explained variance.
    Per-sequence SST contributions use the GLOBAL held-out mean, allowing a
    sequence bootstrap of error sums (with this reference mean held fixed).
    """
    y, p = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 3 or y.shape[0] == 0:
        raise ValueError('target/prediction must have identical nonempty N x P x C shapes')
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('nonfinite target or prediction')
    sse = np.square(y - p).sum((1, 2))
    mean = y.mean((0, 1), keepdims=True)
    sst = np.square(y - mean).sum((1, 2))
    ss, st = float(sse.sum()), float(sst.sum())
    constant = st <= eps
    r2 = (1. if ss <= eps else 0.) if constant else 1. - ss / st
    return {'r2': float(r2), 'sse': ss, 'sst': st, 'constant_target': bool(constant),
            'per_sequence_sse': sse.tolist(), 'per_sequence_sst': sst.tolist()}


def validation_choices(validation):
    """Return lambda indices per time and best time; accepts no test data."""
    val = np.asarray(validation)
    if val.ndim != 2 or 0 in val.shape or not np.isfinite(val).all():
        raise ValueError('expected finite nonempty lambda x time validation scores')
    li = val.argmax(axis=0)
    best = int(val[li, np.arange(val.shape[1])].argmax())
    return li, best



def select_validation(validation, test, lambdas):
    """Select lambda per target time, then time, using validation scores only."""
    val, tst = np.asarray(validation), np.asarray(test)
    if val.ndim != 2 or val.shape != tst.shape or val.shape[0] != len(lambdas):
        raise ValueError('expected equal lambda x time score matrices')
    if not np.isfinite(val).all() or not np.isfinite(tst).all():
        raise ValueError('nonfinite scores')
    li, best = validation_choices(val)
    cols = np.arange(val.shape[1])
    v, t = val[li, cols], tst[li, cols]
    return {'lambda_indices': li.tolist(), 'lambdas': [float(lambdas[i]) for i in li],
            'validation_r2_by_time': v.tolist(), 'test_r2_by_time': t.tolist(),
            'time_index': best, 'selected_validation_r2': float(v[best]),
            'selected_test_r2': float(t[best])}


def time_indices(steps, times=None, fractions=None):
    """Teacher QUERY indices 0..steps-1. Fraction 1 means the last query."""
    if steps < 2:
        raise ValueError('--teacher_steps must be >=2')
    if times is not None and fractions is not None:
        raise ValueError('use --times or --fractions, not both')
    if times is not None:
        ids = [int(v) for v in times.split(',')]
    else:
        fs = [float(v) for v in (fractions or '0,0.125,0.25,0.375,0.5,0.625,0.75,0.875,1').split(',')]
        if any(not np.isfinite(v) or v < 0 or v > 1 for v in fs):
            raise ValueError('--fractions must be in [0,1]')
        ids = [min(int(round(v * steps)), steps - 1) for v in fs]
    if not ids or any(k < 0 or k >= steps for k in ids):
        raise ValueError('sampled times must be query indices in [0, teacher_steps-1]')
    return sorted(set(ids))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=['elf', 'lm1b', 'owt'], default='elf')
    p.add_argument('--student', help='existing local checkpoint override')
    p.add_argument('--teacher', help='existing local checkpoint override')
    p.add_argument('--n', type=int, default=64)
    p.add_argument('--tokens', type=int, default=32, help='fixed evenly spaced positions per sequence')
    p.add_argument('--bs', type=int, default=2)
    p.add_argument('--teacher_steps', type=int, default=None, help='default ELF 64 / FMLM 128')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--times', help='comma separated teacher QUERY indices (endpoint excluded)')
    group.add_argument('--fractions', help='fraction grid; 1 means last query, not endpoint')
    p.add_argument('--lambdas', default='0.0001,0.001,0.01,0.1,1,10')
    p.add_argument('--feature_dim', type=int, default=None,
                   help='SMOKE ONLY: fixed seeded Gaussian projection of inputs; default full dimension')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--w', type=float, default=2.5, help='ELF guidance/self-conditioning scale')
    p.add_argument('--out', required=True, help='new JSON output path')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    a.teacher_steps = a.teacher_steps or (64 if a.model == 'elf' else 128)
    if a.bs < 1 or a.tokens < 1 or (a.feature_dim is not None and a.feature_dim < 1):
        p.error('bs/tokens/feature_dim must be positive')
    sequence_splits(a.n, a.seed)
    a.indices = time_indices(a.teacher_steps, a.times, a.fractions)
    a.ridge_lambdas = [float(v) for v in a.lambdas.split(',')]
    if not a.ridge_lambdas or any(not np.isfinite(v) or v <= 0 for v in a.ridge_lambdas):
        p.error('--lambdas must be finite and strictly positive')
    return a


def checkpoint_metadata(path):
    """Record actual local files, sizes and mtimes without hashing multi-GB weights."""
    path = Path(path).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'checkpoint directory missing: {path}')
    files = []
    for f in sorted(path.iterdir()):
        if f.is_file() and (f.suffix in ('.bin', '.safetensors', '.pt', '.pth', '.json', '.yml', '.yaml')
                            or f.name.startswith('checkpoint_')):
            st = f.stat()
            files.append({'name': f.name, 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns})
    return {'path': str(path), 'files': files}


def collect(a, torch):
    """Stream trajectories, retaining ONLY selected token hiddens/targets on CPU."""
    torch.manual_seed(a.seed)
    generator = torch.Generator(device='cuda').manual_seed(a.seed)
    sources, targets = {}, {}
    sampled_times = []
    meta = {}

    def append(store, name, tensor, positions):
        # Detach/copy before the next trajectory step. No full-vocabulary outputs retained.
        store.setdefault(name, []).append(tensor[:, positions].detach().float().cpu().numpy().copy())

    if a.model == 'elf':
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'elf'))
        import elf_common as E
        sp, tp = a.student or E.STUDENT, a.teacher or E.TEACHER
        # Enforce local checkpoints before any loader can consider network resolution.
        meta = {'student': checkpoint_metadata(sp), 'teacher': checkpoint_metadata(tp)}
        student, teacher = E.load_elf(sp), E.load_elf(tp)
        length = int(student.cfg['max_length'])
        if teacher.cfg['max_length'] != length or teacher.text_encoder_dim != student.text_encoder_dim:
            raise ValueError('student/teacher latent geometry differs')
        grid = E.pd_grid(teacher.cfg, a.teacher_steps, quantile=True)
        sampled_times = [{'step': k, 't': float(grid[k])} for k in a.indices]
        positions = np.linspace(0, length - 1, min(a.tokens, length), dtype=int).tolist()
        for start in range(0, a.n, a.bs):
            n = min(a.bs, a.n - start)
            z = E.noise(student, n, generator)
            answer, hs = E.one_step(student, z, a.w, return_hidden=True)
            for i, h in enumerate(hs):
                append(sources, f'student/layer_{i}', h, positions)
            append(sources, 'student/answer', answer, positions)
            append(targets, 'student_answer', answer, positions)
            del hs, answer
            prev = torch.zeros_like(z)
            scale = torch.full((n,), a.w, device='cuda')
            for k in range(a.teacher_steps):
                known = k in a.indices
                t = torch.full((n,), grid[k], device='cuda')
                xhat, _, hs = E.run_blocks(teacher, torch.cat([z, prev], -1), t, scale,
                                           return_hidden=known)
                if known:
                    name = f'teacher/step_{k}'
                    append(sources, name, hs[-1], positions)
                    append(targets, name, xhat, positions)
                z = z + (grid[k + 1] - grid[k]) * (xhat - z) / max(1. - grid[k], teacher.cfg['t_eps'])
                prev = xhat
                del hs
            print(f'collected {start + n}/{a.n} ELF sequences', flush=True)
        instrument = 'ELF teacher clean latent xhat, 512-dimensional native final head'
        answer_instrument = 'student one-step clean latent xhat'
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import lens
        suffix = 'LM1B' if a.model == 'lm1b' else 'OWT'
        sp = a.student or str(Path(lens.CKPT_DIR) / f'FMLM-B-{suffix}')
        tp = a.teacher or str(Path(lens.CKPT_DIR) / f'FLM-B-{suffix}')
        meta = {'student': checkpoint_metadata(sp), 'teacher': checkpoint_metadata(tp)}
        student, teacher = lens.load_backbone(sp), lens.load_backbone(tp)
        length, vocab = int(student.config.model.length), int(student.vocab_size)
        if int(teacher.config.model.length) != length or int(teacher.vocab_size) != vocab:
            raise ValueError('student/teacher vocabulary or length differs')
        lut = lens.TimeLUT(vocab)
        positions = np.linspace(0, length - 1, min(a.tokens, length), dtype=int).tolist()
        tau = torch.linspace(0., 1., a.teacher_steps + 1, device='cuda')
        ts = lut.tau_to_t(tau)
        sampled_times = [{'step': k, 'tau': float(tau[k]), 't': float(ts[k])} for k in a.indices]
        for start in range(0, a.n, a.bs):
            n = min(a.bs, a.n - start)
            z = torch.randn(n, length, vocab, generator=generator, device='cuda')
            hs, _ = lens.hidden_states(student, z, 0., 1.)
            for i, h in enumerate(hs):
                append(sources, f'student/layer_{i}', h, positions)
            # Bounded 768-d surrogate of own answer, before adaptive modulation/head.
            answer = student.output_layer.norm_final(hs[-1]).float()
            append(sources, 'student/answer', answer, positions)
            append(targets, 'student_answer', answer, positions)
            del hs, answer
            for k in range(a.teacher_steps):
                hs, cond = lens.hidden_states(teacher, z, tau[k])
                if k in a.indices:
                    name = f'teacher/step_{k}'
                    append(sources, name, hs[-1], positions)
                    append(targets, name, teacher.output_layer.norm_final(hs[-1]), positions)
                probs = lens.readout(teacher, hs[-1], cond).exp()
                del hs, cond
                if k != a.teacher_steps - 1:
                    z = z + (ts[k + 1] - ts[k]) * (probs - z) / (1. - ts[k] + 1e-5)
                del probs
            print(f'collected {start + n}/{a.n} FMLM sequences', flush=True)
        instrument = 'FMLM teacher final norm_final hidden (learned LayerNorm, before AdaLN/head), 768-dimensional'
        answer_instrument = 'student final norm_final hidden; bounded own-answer surrogate, NOT token probabilities'
    sources = {k: np.concatenate(v, axis=0) for k, v in sources.items()}
    targets = {k: np.concatenate(v, axis=0) for k, v in targets.items()}
    del student, teacher
    torch.cuda.empty_cache()
    return sources, targets, {'checkpoints': meta, 'positions': positions, 'sequence_length': length,
                              'sampled_times': sampled_times, 'target_instrument': instrument,
                              'student_answer_instrument': answer_instrument}


def fit_source(x, centered_targets, splits, lambdas, torch):
    """CUDA ridge with one eigensolve per source; select lambda separately per target.

    Inputs/targets have train-only per-position means removed. Their global train
    means are zero, so the centered intercept is fixed at zero. Ridge penalty is
    lambda * mean(diag(X_train^T X_train)); no held-out data enters the solve.
    """
    names = list(centered_targets)
    dims = [centered_targets[k].shape[-1] for k in names]
    bounds = np.cumsum([0] + dims)
    tensors = {}
    for split, ids in splits.items():
        xx = torch.as_tensor(x[ids].reshape(-1, x.shape[-1]), dtype=torch.float64, device='cuda')
        yy = torch.as_tensor(np.concatenate([centered_targets[k][ids] for k in names], axis=-1),
                             dtype=torch.float64, device='cuda').reshape(xx.shape[0], -1)
        tensors[split] = (xx, yy)
    xt, yt = tensors['train']
    gram, rhs = xt.T @ xt, xt.T @ yt
    scale = torch.diagonal(gram).mean().clamp_min(1e-12)
    eigenvalues, vectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0.)
    transformed = vectors.T @ rhs
    best = np.full(len(names), -np.inf)
    best_lam = np.zeros(len(names), dtype=int)
    weights = torch.zeros_like(rhs)
    val_curves = np.empty((len(lambdas), len(names)))
    xv, yv = tensors['val']
    yv_mean = yv.mean(0, keepdim=True)
    val_sst = [((yv[:, bounds[j]:bounds[j + 1]] - yv_mean[:, bounds[j]:bounds[j + 1]]) ** 2).sum()
               for j in range(len(names))]
    for l, lam in enumerate(lambdas):
        w = vectors @ (transformed / (eigenvalues[:, None] + lam * scale))
        pv = xv @ w
        for j, name in enumerate(names):
            lo, hi = bounds[j:j + 2]
            sse = ((pv[:, lo:hi] - yv[:, lo:hi]) ** 2).sum()
            st = val_sst[j]
            score = (torch.where(sse <= 1e-12, 1., 0.) if st <= 1e-12 else 1. - sse / st).item()
            val_curves[l, j] = score
            if score > best[j]:
                best[j], best_lam[j] = score, l
                weights[:, lo:hi] = w[:, lo:hi]
    # The same test-independent selector is exercised by the CPU regressions.
    selected_lambdas, _ = validation_choices(val_curves)
    if not np.array_equal(selected_lambdas, best_lam):
        raise RuntimeError('inconsistent regularization selection')
    # Test prediction happens only after ALL validation choices above are fixed.
    test_x, _ = tensors['test']
    pred = (test_x @ weights).cpu().numpy().reshape(len(splits['test']), x.shape[1], -1)
    rows = {}
    for j, name in enumerate(names):
        metrics = score_predictions(centered_targets[name][splits['test']], pred[:, :, bounds[j]:bounds[j + 1]])
        metrics.update({'lambda': float(lambdas[best_lam[j]]), 'lambda_index': int(best_lam[j]),
                        'validation_r2': float(best[j]), 'validation_r2_by_lambda': val_curves[:, j].tolist()})
        rows[name] = metrics
    return rows


def run(a, torch):
    sources, targets, metadata = collect(a, torch)
    sources = add_target_sources(sources, targets, a.indices)
    splits = sequence_splits(a.n, a.seed)
    centered_targets = {k: center_positions(v, splits['train'])[0] for k, v in targets.items()}
    times = [f'teacher/step_{k}' for k in a.indices]
    report = {'schema_version': 1, 'args': vars(a), 'metadata': metadata,
              'actual_n': next(iter(sources.values())).shape[0],
              'target_dimensions': {k: int(v.shape[-1]) for k, v in targets.items()},
              'split_sequence_ids': {k: v.tolist() for k, v in splits.items()},
              'split_sequence_counts': {k: len(v) for k, v in splits.items()},
              'split_token_counts': {k: len(v) * len(metadata['positions']) for k, v in splits.items()},
              'protocol': {'centering': 'per-position train sequence means, separately for every source and target',
                           'ridge': 'CUDA float64; zero centered intercept; lambda times mean diagonal train Gram',
                           'selection': 'lambda per source/target on validation; time per source on validation; no test selection',
                           'test_r2': 'variance weighted, held-out global token mean after train-only position centering',
                           'constant_target_policy': 'finite R2: exact=1, otherwise=0; constant_target flag retained',
                           'bootstrap': 'per-sequence SSE/SST contributions; SST reference is fixed held-out mean',
                           'feature_projection_smoke_only': a.feature_dim is not None,
                           'feature_projection': {'distribution': 'Gaussian divided by sqrt(projected_dim)',
                                                  'seed': a.seed + 1103, 'shared_by_raw_dimension': True},
                           'cross_family_comparison': 'absolute R2 incomparable: ELF clean latent vs FMLM normalized hidden',
                           'clock_claim': 'neither high scores nor diagonal native controls prove a depth clock',
                           'source_instruments': {
                               'student/layer_i': 'student one-step hidden, including h0 input baseline',
                               'student/answer': metadata['student_answer_instrument'],
                               'teacher/step_k': 'known-time teacher raw final hidden to all targets via ridge',
                               'teacher_target/step_k': 'teacher target at known time to all targets via identical ridge',
                           },
                           'target_cross_prediction': 'teacher_target/step_k rows use target vectors as inputs; '
                                                      'learnable cross-time relations, distinct from native similarity',
                           'conditional_residual_information': 'not implemented in this initial diagnostic'},
              'target_order': times + ['student_answer'], 'sources': {}, 'native_known_time_confusion': {}}
    rng = np.random.default_rng(a.seed + 1103)
    projections = {}
    for source, raw in sources.items():
        x, _ = center_positions(raw, splits['train'])
        if a.feature_dim is not None and a.feature_dim < x.shape[-1]:
            dim = x.shape[-1]
            if dim not in projections:
                projections[dim] = (rng.standard_normal((dim, a.feature_dim)) / np.sqrt(a.feature_dim)).astype(np.float32)
            x = x @ projections[dim]
        rows = fit_source(x, centered_targets, splits, a.ridge_lambdas, torch)
        val_time = [rows[t]['validation_r2'] for t in times]
        _, chosen = validation_choices(np.asarray(val_time)[None, :])
        report['sources'][source] = {'feature_dim': int(x.shape[-1]), 'raw_feature_dim': int(raw.shape[-1]),
                                      'fits': rows,
                                      'validation_selected_time': metadata['sampled_times'][chosen],
                                      'validation_selected_time_index': chosen,
                                      'selected_test_r2': rows[times[chosen]]['r2'],
                                      'validation_r2_by_time': val_time,
                                      'test_r2_by_time': [rows[t]['r2'] for t in times]}
        print(f'fitted {source}; validation-selected step {a.indices[chosen]}', flush=True)
    # Native head positive control: known-time teacher hidden -> own target, no
    # fitted parameters. For ELF this is final_layer(h), for FMLM norm_final(h).
    # We retained those exact outputs as targets, so their same-time match is an
    # algebraic identity. Off-diagonal scores reveal correlated/ambiguous times.
    for source in times:
        report['native_known_time_confusion'][source] = {
            target: score_predictions(centered_targets[target][splits['test']],
                                       centered_targets[source][splits['test']])
            for target in times}
    report['native_control_note'] = ('Same-time native diagonal is an algebraic identity, not independent '
                                     'model validation. Full cross-time matrix measures target similarity; '
                                     'ridge teacher-source rows measure hidden instrument recoverability, and '
                                     'teacher_target source rows measure learnable target-to-target relations.')
    return report


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    if out.exists() and not a.overwrite:
        raise FileExistsError(f'refusing existing output: {out}; use --overwrite explicitly')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU collection/fits must run inside Slurm (SLURM_JOB_ID missing)')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for model collection and ridge fits')
    start = time.time()
    with torch.inference_mode():
        result = run(a, torch)
    result['runtime_seconds'] = time.time() - start
    result['runtime'] = {'torch': torch.__version__, 'numpy': np.__version__,
                         'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(),
                         'slurm_job_id': os.environ['SLURM_JOB_ID']}
    out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create protects historical artifacts even if another job races.
    with out.open('w' if a.overwrite else 'x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
