"""CPU audit of input-noise influence versus native token commitment order.

Confidence matching is within sequence, with exact token distance and separate
left/right confidence bins. Opposite commitment orders receive equal cell weight.
This is an association of input-noise sensitivity with commitment, not evidence
that an early discrete decision mediates a later decision inside the network.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def extract_pairs(commit, dependency, confidence, max_distance=16):
    commit, dependency, confidence = map(np.asarray, (commit, dependency, confidence))
    length = len(commit)
    if commit.shape != (length,) or confidence.shape != (length,) or dependency.shape != (length, length):
        raise ValueError('Expected one sequence of commits/confidence and source x target dependency')
    if not all(np.isfinite(v).all() for v in (commit, dependency, confidence)):
        raise ValueError('Nonfinite archived measurements')
    left, right = np.triu_indices(length, 1)
    keep = (right - left <= max_distance) & (commit[left] != commit[right])
    left, right = left[keep], right[keep]
    left_early = commit[left] < commit[right]
    lr, rl = dependency[left, right].astype(float), dependency[right, left].astype(float)
    return {'left_right': lr, 'right_left': rl, 'left_early': left_early,
            'distance': right - left, 'left_conf': confidence[left], 'right_conf': confidence[right],
            'early_late': np.where(left_early, lr, rl), 'late_early': np.where(left_early, rl, lr)}


def match_reversals(pairs, confidence_edges):
    """Balance both commitment orders in confidence/distance cells of ONE sequence."""
    left_bin = np.searchsorted(confidence_edges, pairs['left_conf'], side='right')
    right_bin = np.searchsorted(confidence_edges, pairs['right_conf'], side='right')
    width = len(confidence_edges) + 1
    cell = (pairs['distance'] * width + left_bin) * width + right_bin
    weights, early, late, imbalance = [], [], [], []
    matched_cells = 0
    for key in np.unique(cell):
        pos = (cell == key) & pairs['left_early']
        neg = (cell == key) & ~pairs['left_early']
        weight = min(int(pos.sum()), int(neg.sum()))
        if not weight:
            continue
        weights.append(weight)
        early.append((pairs['left_right'][pos].mean() + pairs['right_left'][neg].mean()) / 2)
        late.append((pairs['right_left'][pos].mean() + pairs['left_right'][neg].mean()) / 2)
        imbalance.append((abs(pairs['left_conf'][pos].mean() - pairs['left_conf'][neg].mean()) +
                          abs(pairs['right_conf'][pos].mean() - pairs['right_conf'][neg].mean())) / 2)
        matched_cells += 1
    if not weights:
        return {'early_late': None, 'late_early': None, 'matched_pairs': 0, 'matched_cells': 0,
                'mean_absolute_endpoint_confidence_imbalance': None}
    return {'early_late': float(np.average(early, weights=weights)),
            'late_early': float(np.average(late, weights=weights)),
            'matched_pairs': 2 * int(sum(weights)), 'matched_cells': matched_cells,
            'mean_absolute_endpoint_confidence_imbalance': float(np.average(imbalance, weights=weights))}


def summarize_directions(early, late, n_boot=5000):
    early, late = np.asarray(early, dtype=float), np.asarray(late, dtype=float)
    if early.ndim != 1 or early.shape != late.shape or not len(early):
        raise ValueError('Need nonempty aligned per-sequence direction arrays')
    if not np.isfinite(early).all() or not np.isfinite(late).all():
        raise ValueError('Nonfinite sequence summaries')
    rng = np.random.default_rng(20261103)
    ix = rng.integers(0, len(early), size=(n_boot, len(early)))
    e, l = early[ix].mean(1), late[ix].mean(1)
    result = {'n_sequences': len(early), 'earlier_to_later_mean': float(early.mean()),
              'later_to_earlier_mean': float(late.mean()), 'difference': float((early - late).mean()),
              'difference_ci95': np.quantile(e - l, [.025, .975]).tolist(),
              'ratio': None, 'ratio_ci95': None,
              'per_sequence_earlier_to_later': early.tolist(),
              'per_sequence_later_to_earlier': late.tolist()}
    if late.mean() > 0 and np.all(l > 0):
        result['ratio'] = float(early.mean() / late.mean())
        result['ratio_ci95'] = np.quantile(e / l, [.025, .975]).tolist()
    return result


def summarize_archive(path):
    with np.load(path) as data:
        commit, dep, confidence = [data[key] for key in ('commit', 'dep', 'conf')]
    pairs = [extract_pairs(c, d, f) for c, d, f in zip(commit, dep, confidence)]
    raw = {}
    for lo, hi in ((1, 1), (2, 3), (4, 8), (9, 16), (1, 16)):
        early, late, counts = [], [], []
        for pair in pairs:
            mask = (pair['distance'] >= lo) & (pair['distance'] <= hi)
            if mask.any():
                early.append(pair['early_late'][mask].mean())
                late.append(pair['late_early'][mask].mean())
                counts.append(int(mask.sum()))
        raw[f'{lo}-{hi}'] = {**summarize_directions(early, late), 'n_unordered_pairs': sum(counts)}
    matched = {}
    for bins in (5, 10, 20):
        edges = np.unique(np.quantile(confidence, np.arange(1, bins) / bins))
        rows = [match_reversals(pair, edges) for pair in pairs]
        available = [row for row in rows if row['matched_pairs']]
        matched[str(bins)] = {
            'requested_confidence_bins': bins, 'confidence_edges': edges.tolist(),
            'distance_control': 'exact distance, 1 through 16',
            'matched_pair_mass': sum(row['matched_pairs'] for row in rows),
            'eligible_unordered_pairs': sum(len(pair['distance']) for pair in pairs),
            'per_sequence_cells': rows,
            'direction': summarize_directions([row['early_late'] for row in available],
                                             [row['late_early'] for row in available]) if available else None}
    numerics = {}
    for lo, hi in ((1, 16), (17, dep.shape[1] - 1)):
        left, right = np.triu_indices(dep.shape[1], 1)
        keep = (right - left >= lo) & (right - left <= hi)
        directed = np.concatenate([dep[:, left[keep], right[keep]].reshape(-1),
                                   dep[:, right[keep], left[keep]].reshape(-1)])
        numerics[f'{lo}-{hi}'] = {
            'n_directed_pairs': len(directed), 'negative_fraction': float((directed < 0).mean()),
            'absolute_below_1e-6_fraction': float((np.abs(directed) < 1e-6).mean()),
            'kl_quantiles_0_01_10_50_90_99_100': np.quantile(directed, [0, .01, .1, .5, .9, .99, 1]).tolist()}
    return {'source': str(path), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'n_sequences': len(commit), 'sequence_length': commit.shape[1],
            'raw': raw, 'confidence_matched_order_reversals': matched, 'numerics': numerics}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', type=Path, default=Path(__file__).resolve().parent / 'results')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = {
        'protocol': 'Unordered unequal-commit token pairs, distance1–16. D[source,target]. '
                    'Sequence-equal directional means and paired whole-sequence bootstrap. '
                    'Within-sequence exact-distance, left-confidence-bin, right-confidence-bin cells; '
                    'both commitment orderings required. Each ordering gets min(n_left_early,n_right_early) '
                    'effective pair mass. Confidence-bin edges fixed from archived samples. '
                    'Primary ten bins; five/twenty are prespecified width sensitivity. No KL clipping.',
        'limitations': [
            'Original singleton baselines and batched perturbations differ numerically; no matched-shape null is archived.',
            'Nearby pairs reduce exposure to tiny effects but do not repair that numerical control.',
            'Confidence bins are approximate controls; residual within-bin confounding and restricted overlap remain.',
            'Sequences are the uncertainty unit; only eight independent OWT sequences.',
            'Input-noise intervention does not isolate early discrete decisions or establish internal causal scheduling.',
            'Intervals condition on these fitted checkpoints and the archived two perturbation resamples; no multiplicity correction.'],
        'datasets': {name: summarize_archive(a.results_root / 'dependency' / name / 'dependency.npz')
                     for name in ('lm1b', 'owt')}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    for name, d in result['datasets'].items():
        print(name, 'raw ratio', d['raw']['1-16']['ratio'])
        for bins, row in d['confidence_matched_order_reversals'].items():
            print('bins', bins, 'matched mass', row['matched_pair_mass'],
                  'ratio/CI', row['direction']['ratio'], row['direction']['ratio_ci95'])
    print(a.out)


if __name__ == '__main__':
    main()
