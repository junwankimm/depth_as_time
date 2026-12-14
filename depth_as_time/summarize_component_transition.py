"""Compare prespecified transition slots against neighbors using identical donors.

The source experiments chose the slots from earlier readout transitions. This
analysis does not select a slot or donor subset by intervention score.
"""
import json
from pathlib import Path

import numpy as np


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parent / 'results/mechanism_audit'
    cases = [('LM1B', root / 'pilot-222249/lm1b_transition.json', 6),
             ('OWT', root / 'iteration_owt_seed0.json', 4)]
    result = {'protocol': 'fixed donor intersection excludes transition and its two neighbors; '
                          'mean over donors then paired sequence bootstrap; no slot selection', 'models': {}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for (label, path, center), ax in zip(cases, axes):
        data = json.loads(path.read_text())
        assert data['identity_controls']['all_passed']
        slots = [center - 1, center, center + 1]
        donors = [i for i in data['requested_donors'] if i not in slots]
        rows = {}
        for component in ('attention', 'mlp', 'modulation'):
            values = []
            for slot in slots:
                selected = [r for r in data['interventions'] if r['recipient'] == slot
                            and r['donor'] in donors and r['component'] == component
                            and r['oracle_norm_matching']]
                assert sorted(r['donor'] for r in selected) == sorted(donors)
                values.append(np.array([r['token_agreement'] for r in selected]).mean(0))
            rows[component] = np.array(values)
            ax.plot(slots, rows[component].mean(1), marker='o', label=component)
        gap = rows['attention'] - rows['mlp']
        contrast = gap[1] - (gap[0] + gap[2]) / 2
        rng = np.random.default_rng(20261103)
        means = contrast[rng.integers(0, len(contrast), (5000, len(contrast)))].mean(1)
        result['models'][label] = {'transition': center, 'donors': donors,
            'component_mean_agreement': {k: v.mean(1).tolist() for k, v in rows.items()},
            'contrast_definition': '(attention-minus-MLP agreement at transition) minus mean of neighbors',
            'contrast_mean': float(contrast.mean()), 'contrast_ci95': np.quantile(means, [.025, .975]).tolist(),
            'per_sequence_contrast': contrast.tolist(), 'n_sequences': len(contrast)}
        ax.set(title=f'{label}: transition block {center}', xlabel='Recipient block',
               ylabel='Agreement with unmodified output', ylim=(0, 1))
        ax.set_xticks(slots)
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('Oracle update-norm matched substitutions, identical nonidentity donor set')
    fig.savefig(root / 'cross_dataset_components.pdf')
    fig.savefig(root / 'cross_dataset_components.png', dpi=160)
    with (root / 'cross_dataset_components.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result['models'], indent=2))


if __name__ == '__main__':
    main()
