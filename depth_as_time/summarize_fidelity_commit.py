"""Exploratory fidelity retention by native commit, controlling confidence/frequency separately."""
import json
from pathlib import Path

import numpy as np


def masked_effect(delta, mask):
    count = mask.sum(1)
    numerator = (delta * mask).sum(1)
    result = {'n_tokens': int(count.sum()), 'n_sequences': int((count > 0).sum()),
              'mean': None, 'ci95': None}
    if not count.sum():
        return result
    result['mean'] = float(numerator.sum() / count.sum())
    rng = np.random.default_rng(20261111)
    ix = rng.integers(0, len(count), (5000, len(count)))
    denominators = count[ix].sum(1)
    samples = numerator[ix].sum(1)[denominators > 0] / denominators[denominators > 0]
    result['ci95'] = np.quantile(samples, [.025, .975]).tolist()
    return result


def main():
    root = Path(__file__).resolve().parent / 'results/mechanism_audit'
    out = root / 'fidelity_by_commit.json'
    if out.exists():
        raise FileExistsError(out)
    with np.load(root / 'fidelity_commit_covariates.npz') as arr:
        y, commit, confidence = [arr[k] for k in ('y', 'commit', 'confidence')]
    with np.load(root / 'share_pilot_seed0/all/initial.npz') as arr:
        frequency = np.bincount(arr['teacher_tokens'].reshape(-1), minlength=30522)[y]
    valid = ~np.isin(y, [0, 100, 101, 102, 103])
    edges = np.quantile(confidence[valid], [.2, .4, .6, .8])
    conf_bin = np.digitize(confidence, edges)
    freq_bin = np.digitize(frequency, [1, 3, 11])
    result = {'protocol': 'Exploratory paired token-correctness gain of own-MLP6 over own-MLP7. '
                         'Native output-depth7 vs neighbors6/8. BERT special IDs excluded. '
                         'Confidence quintiles and independent generated wordpiece frequency stratified separately. '
                         'Bootstrap whole sequences, pooled token mean within each group. '
                         'No semantic labels, teacher-time calibration, causal mediation or multiplicity correction.',
              'confidence_edges': edges.tolist(), 'frequency_bins': ['0', '1-2', '3-10', '>10'], 'models': {}}
    cases = ['anchor_own_seed0_quality_3000', 'anchor_own_seed0_quality_10000',
             'anchor_own_seed1_quality_10000']
    for name in cases:
        correct = []
        for variant in ('anchor6', 'anchor7'):
            with np.load(root / f'{name}_{variant}.npz') as arr:
                assert np.array_equal(y, arr['teacher_tokens'])
                correct.append(arr['student_tokens'] == y)
        delta = correct[0].astype(float) - correct[1]
        r = {'by_commit': {str(k): masked_effect(delta, valid & (commit == k)) for k in range(13)},
             'by_confidence': {}, 'by_frequency': {}}
        for label, bins, n in [('confidence', conf_bin, 5), ('frequency', freq_bin, 4)]:
            for b in range(n):
                r[f'by_{label}'][str(b)] = {
                    'transition': masked_effect(delta, valid & (bins == b) & (commit == 7)),
                    'neighbors': masked_effect(delta, valid & (bins == b) & np.isin(commit, [6, 8]))}
        result['models'][name] = r
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name, label, color in [(cases[0], 'Own init, seed0 / 3k', '#7b9fb6'),
                                (cases[1], 'Own init, seed0 / 10k', '#246b9b'),
                                (cases[2], 'Own init, seed1 / 10k', '#258870')]:
        rows = [result['models'][name]['by_commit'][str(k)] for k in range(13)]
        axes[0].plot(range(13), [100 * r['mean'] if r['mean'] is not None else np.nan for r in rows],
                     marker='o', color=color, label=label)
    axes[0].axvline(7, color='gray', linestyle='--', lw=1)
    axes[0].set(xlabel='Original FMLM native permanent-commit depth',
                ylabel='Anchor6 minus anchor7 token retention (pp)', title='Where is fidelity retained?', xticks=range(0, 13, 2))
    axes[0].legend(fontsize=8)
    for kind, label, color in [('transition', 'Commit at7', '#258870'),
                               ('neighbors', 'Commit at6 or8', '#8a8a8a')]:
        rows = [result['models'][cases[2]]['by_confidence'][str(i)][kind] for i in range(5)]
        ys = np.array([r['mean'] if r['mean'] is not None else np.nan for r in rows]) * 100
        axes[1].plot(range(1, 6), ys, marker='o', label=label, color=color)
    axes[1].set(xlabel='Original FMLM confidence quintile (low to high)',
                ylabel='Anchor6 minus anchor7 retention (pp)', title='Confidence-stratified: seed1 / 10k', xticks=range(1, 6))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.axhline(0, color='gray', lw=1)
        ax.grid(alpha=.2)
    fig.suptitle('Exploratory native-readout analysis; not a semantic or teacher-time clock')
    fig.savefig(root / 'fidelity_by_commit.pdf')
    fig.savefig(root / 'fidelity_by_commit.png', dpi=160)
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(out)


if __name__ == '__main__':
    main()
