"""Paired retention by native commitment, with joint confidence/frequency overlap controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def matched_moments(delta, transition, strata, valid, balance):
    """Within each sequence/stratum give both groups min(n_transition,n_neighbor) mass."""
    if not all(x.shape == delta.shape for x in (transition, strata, valid, balance)):
        raise ValueError('Token arrays must have identical shapes')
    result = {key: np.zeros(len(delta)) for key in
              ('weight', 'transition_sum', 'neighbor_sum', 'balance_transition_sum', 'balance_neighbor_sum')}
    for seq in range(len(delta)):
        for cell in np.unique(strata[seq, valid[seq]]):
            mask = valid[seq] & (strata[seq] == cell)
            left, right = mask & transition[seq], mask & ~transition[seq]
            weight = min(left.sum(), right.sum())
            if not weight:
                continue
            result['weight'][seq] += weight
            for label, take in [('transition', left), ('neighbor', right)]:
                result[label + '_sum'][seq] += weight * delta[seq, take].mean()
                result['balance_' + label + '_sum'][seq] += weight * balance[seq, take].mean()
    return result


def summarize_moments(left, right, left_count, right_count, n_boot=5000):
    result = {'transition_gain': None, 'neighbor_gain': None, 'contrast': None, 'contrast_ci95': None}
    if not left_count.sum() or not right_count.sum():
        return result
    result['transition_gain'] = float(left.sum() / left_count.sum())
    result['neighbor_gain'] = float(right.sum() / right_count.sum())
    result['contrast'] = result['transition_gain'] - result['neighbor_gain']
    rng = np.random.default_rng(20261119)
    ix = rng.integers(len(left), size=(n_boot, len(left)))
    nl, nr = left_count[ix].sum(1), right_count[ix].sum(1)
    valid = (nl > 0) & (nr > 0)
    difference = left[ix].sum(1)[valid] / nl[valid] - right[ix].sum(1)[valid] / nr[valid]
    result['contrast_ci95'] = np.quantile(difference, [.025, .975]).tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--covariates', type=Path, required=True)
    p.add_argument('--first', type=Path, required=True, help='NPZ of transition-preserving compressed model')
    p.add_argument('--second', type=Path, required=True, help='NPZ of neighboring-anchor compressed model')
    p.add_argument('--frequency-reference', type=Path, required=True, help='Independent token-frequency calibration')
    p.add_argument('--frequency-source', choices=('generated', 'real'), default='generated')
    p.add_argument('--frequency-sequences', type=int, help='Use the declared first N calibration sequences')
    p.add_argument('--transition', type=int, required=True, help='Output depth, one greater than block index')
    p.add_argument('--special-ids', required=True, help='Comma-separated source tokenizer special IDs')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with np.load(a.covariates) as saved:
        y, commit, confidence = [saved[k] for k in ('y', 'commit', 'confidence')]
    correct = []
    for path in (a.first, a.second):
        with np.load(path) as saved:
            if not np.array_equal(y, saved['teacher_tokens']):
                raise ValueError(f'Original evaluation tokens differ: {path}')
            correct.append(saved['student_tokens'] == y)
    delta = correct[0].astype(float) - correct[1]
    with np.load(a.frequency_reference) as saved:
        calibration = saved['teacher_tokens' if a.frequency_source == 'generated' else 'tokens']
        if a.frequency_sequences is not None:
            if not 0 < a.frequency_sequences <= len(calibration):
                raise ValueError('Invalid calibration sequence count')
            calibration = calibration[:a.frequency_sequences]
        if calibration.shape == y.shape and np.array_equal(calibration, y):
            raise ValueError('Frequency calibration cannot reuse evaluation tokens')
        frequency = np.bincount(calibration.reshape(-1), minlength=int(y.max()) + 1)[y]
    valid = ~np.isin(y, [int(i) for i in a.special_ids.split(',')])
    transition = commit == a.transition
    neighbors = np.isin(commit, [a.transition - 1, a.transition + 1])
    left, right = valid & transition, valid & neighbors
    raw = summarize_moments((delta * left).sum(1), (delta * right).sum(1), left.sum(1), right.sum(1))
    raw.update(n_transition=int(left.sum()), n_neighbors=int(right.sum()))
    from depth_as_time.summarize_fidelity_commit import masked_effect
    result = {
        'protocol': 'First-minus-second paired original-token retention. Transition vs adjacent native '
                    'permanent-commit output depths. Within-sequence joint confidence-quantile and independent '
                    f'{a.frequency_source}-text frequency bins, equal min-count mass for both groups per cell. Five confidence '
                    'bins primary; three/ten sensitivity. Frequency bins 0,1-2,3-10,>10. Whole-sequence '
                    'bootstrap with fixed bins. No semantic, mediation, or teacher-time interpretation; '
                    'coarse adjustment and restricted overlap remain.',
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        'frequency_calibration_shape': list(calibration.shape),
        'raw': raw, 'joint_matched': {},
        'by_commit': {str(k): masked_effect(delta, valid & (commit == k)) for k in range(13)},
    }
    freq_bin = np.digitize(frequency, [1, 3, 11])
    for bins in (3, 5, 10):
        edges = np.quantile(confidence[valid], np.arange(1, bins) / bins)
        conf_bin = np.digitize(confidence, edges)
        strata = conf_bin * 4 + freq_bin
        m = matched_moments(delta, transition, strata, left | right, confidence)
        w = m['weight']
        row = summarize_moments(m['transition_sum'], m['neighbor_sum'], w, w)
        row.update(confidence_edges=edges.tolist(), effective_tokens_per_group=float(w.sum()),
                   supported_sequences=int((w > 0).sum()),
                   transition_coverage=float(w.sum() / left.sum()) if left.sum() else 0.,
                   neighbor_coverage=float(w.sum() / right.sum()) if right.sum() else 0.)
        if w.sum():
            row['residual_confidence_difference'] = float(
                (m['balance_transition_sum'] - m['balance_neighbor_sum']).sum() / w.sum())
        result['joint_matched'][str(bins)] = row
    result['source_sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (a.covariates, a.first, a.second, a.frequency_reference, Path(__file__))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({'raw': raw, 'joint_matched': result['joint_matched']}, indent=2))


if __name__ == '__main__':
    main()
