"""Display-only MMD summary: resampling percentiles, no equality-null interval."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def jackknife_standard_error(h):
    h = np.asarray(h, dtype=np.float64)
    n = len(h)
    if h.shape != (n, n) or n < 3 or not np.allclose(h, h.T):
        raise ValueError('Need a symmetric paired kernel with at least three sequences')
    total = h.sum() - np.trace(h)
    deleted = (total - 2 * (h.sum(1) - np.diag(h))) / ((n - 1) * (n - 2))
    return float(np.sqrt((n - 1) / n * np.sum((deleted - deleted.mean()) ** 2)))


def display_row(row, reference=False):
    result = {k: row[k] for k in ('mmd2_u', 'n_sequence_pairs')}
    if not reference:
        result['descriptive_resampling_percentiles_95'] = row['descriptive_sequence_bootstrap_ci95']
        result['resampling_replicates'] = row['bootstrap_replicates']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    from depth_as_time.probe_generation_distribution import paired_kernel
    raw = json.loads(a.raw.read_text())
    cache = {r['metadata']['tokens_sha256']: r for r in raw['feature_caches'].values()}
    def features(ids):
        record = cache[hashlib.sha256(ids.tobytes()).hexdigest()]
        if list(ids.shape) != record['metadata']['shape']:
            raise ValueError('Cached token shape mismatch')
        with np.load(record['path']) as data:
            metadata = json.loads(str(data['metadata']))
            if metadata != record['metadata']:
                raise ValueError('Cached feature metadata mismatch')
            return data['features']
    result = {'raw_summary_sha256': hashlib.sha256(a.raw.read_bytes()).hexdigest(),
              'sigma2': raw['sigma2'], 'evaluations': {},
              'protocol': 'Raw estimates unchanged. Bands are descriptive resampling percentiles, '
                'not confidence intervals or null tests. Ordinary empirical bootstrap is biased near '
                'the degenerate equality null, so original-split reference has no band. '
                'Delete-one-sequence jackknife SE is a non-null paired-contrast sensitivity only.',
              'original_split_reference_n512': display_row(raw['original_split_reference_n512'], reference=True)}
    for path, models in raw['evaluations'].items():
        rows, kernels, teacher_ids = {}, {}, None
        for variant in ('anchor6', 'anchor7'):
            with np.load(Path(path).with_name(Path(path).stem + '_' + variant + '.npz')) as data:
                if teacher_ids is None:
                    teacher_ids = data['teacher_tokens'].copy()
                elif not np.array_equal(teacher_ids, data['teacher_tokens']):
                    raise ValueError('Paired reference tokens mismatch')
                kernels[variant] = paired_kernel(features(teacher_ids), features(data['student_tokens']), raw['sigma2'])
        for variant, original in models.items():
            rows[variant] = {size: display_row(original[size]) for size in ('n1024', 'n512')}
            if 'source_model' in original:
                rows[variant]['source_model'] = original['source_model']
        difference = kernels['anchor6'] - kernels['anchor7']
        for size in ('n1024', 'n512'):
            n = int(size[1:])
            row = rows['anchor6_minus_anchor7'][size]
            h = difference[:n, :n]
            point = (h.sum() - np.trace(h)) / (n * (n - 1))
            if not np.isclose(point, row['mmd2_u'], atol=1e-12, rtol=0):
                raise ValueError('Cached features do not reproduce frozen raw estimate')
            row['delete_one_sequence_jackknife_se'] = jackknife_standard_error(h)
        result['evaluations'][path] = rows
    with a.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({p: r['anchor6_minus_anchor7'] for p, r in result['evaluations'].items()}, indent=2))


if __name__ == '__main__':
    main()
