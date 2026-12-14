"""Separate ELF grid-target variation from student error using archived latents."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def decompose(student, targets):
    s, t = np.asarray(student, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    if t.ndim != s.ndim + 1 or t.shape[1:] != s.shape or len(t) < 2:
        raise ValueError('Need multiple grids by sequence by common latent dimensions')
    mean = t.mean(0)
    axes = tuple(range(1, s.ndim))
    mean_error = np.square(s - mean).mean(axes)
    variance = np.square(t - mean).mean((0,) + tuple(a+1 for a in axes))
    random_error = np.square(t - s).mean((0,) + tuple(a+1 for a in axes))
    if not np.allclose(random_error, mean_error+variance, rtol=1e-12, atol=1e-12):
        raise ArithmeticError('Finite-grid bias/variance identity failed')
    return mean, {'student_vs_random_grid_mse': random_error,
                  'student_vs_finite_grid_mean_mse': mean_error,
                  'finite_grid_target_variance': variance,
                  'estimated_infinite_grid_mean_mse': mean_error-variance/(len(t)-1),
                  'estimated_conditional_grid_variance': variance*len(t)/(len(t)-1)}


def scalar_fit(x, y):
    denominator = float(np.square(x, dtype=np.float64).sum())
    if denominator <= 0:
        raise ValueError('Degenerate student output')
    return float(np.multiply(x, y, dtype=np.float64).sum()/denominator)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    manifest = json.loads(a.manifest.read_text())
    specs = {(v['namespace'], v['name']): v for v in manifest['arrays']}
    hashes = {}
    def load(key):
        row = specs[key]
        path = a.manifest.parent/row['file']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row['sha256']:
            raise ValueError(f'Feature hash mismatch: {path}')
        hashes[str(path)] = digest
        return np.load(path).astype(np.float64)
    student = load(('source', 'student/answer'))
    targets = load(('endpoint', 'per_grid'))
    mean, per_sequence = decompose(student, targets)
    train, test = [np.asarray(manifest['split_sequence_ids'][k]) for k in ('train', 'test')]
    alpha = scalar_fit(student[train], mean[train])
    oracle = scalar_fit(student[test], mean[test])
    error = np.square(alpha*student[test]-mean[test]).mean((1,2))
    original = per_sequence['student_vs_finite_grid_mean_mse'][test]
    rng = np.random.default_rng(20261103)
    draws = rng.integers(0, len(test), (5000, len(test)))
    reduction = original-error
    result = {
        'protocol': 'Fixed archived128 sequences, eight shared independent teacher grids,64 sampled positions. '
        'Scalar fitted only on80 training sequences and evaluated on24 held-out sequences. '
        'Finite-grid decomposition is exact. Infinite-grid terms are unbiased moment estimators under iid grids, '
        'not observed ground truth or an assertion that eight grids suffice. Sequence resampling conditions '
        'on the eight grids and fitted scalar; it does not cover grid randomness or checkpoint uncertainty.',
        'finite_grid_moments': {k: float(v[test].mean()) for k,v in per_sequence.items()},
        'per_test_sequence': {k: v[test].tolist() for k,v in per_sequence.items()},
        'scalar_calibration': {'train_only_alpha': alpha, 'heldout_mse': float(error.mean()),
            'heldout_mse_reduction': float(reduction.mean()),
            'descriptive_sequence_ci95': np.quantile(reduction[draws].mean(1), [.025,.975]).tolist(),
            'relative_heldout_mse_reduction': float(reduction.mean()/original.mean()),
            'oracle_test_alpha': oracle,
            'oracle_test_minimum_mse': float(np.square(oracle*student[test]-mean[test]).mean()),
            'oracle_is_not_a_fitted_heldout_result': True},
        'identity_max_abs_error': float(np.max(np.abs(per_sequence['student_vs_random_grid_mse']-
            per_sequence['student_vs_finite_grid_mean_mse']-per_sequence['finite_grid_target_variance']))),
        'source_sha256': hashes,
        'manifest_sha256': hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_test_sequence','source_sha256')},indent=2))


if __name__ == '__main__':
    main()
