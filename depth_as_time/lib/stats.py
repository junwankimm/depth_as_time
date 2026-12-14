"""Sequence-level bootstrap summaries."""

import numpy as np


def sequence_summary(values, seed=0, n_boot=500):
    """Mean over sequences (axis 0) with a percentile bootstrap 95% interval."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('summary requires nonempty finite per-sequence values')
    result = {'n_sequences': len(values), 'mean': values.mean(axis=0).tolist(),
              'per_sequence': values.tolist(), 'ci95_low': None, 'ci95_high': None}
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
        result['ci95_low'], result['ci95_high'] = np.quantile(means, [.025, .975], axis=0).tolist()
    return result
