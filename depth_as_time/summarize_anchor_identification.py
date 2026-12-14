"""Prespecified slot/source contrasts and convergence, with paired sequence intervals."""
import hashlib
import json
from pathlib import Path

import numpy as np


def interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261111)
    samples = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
            'n_sequences': len(values)}


def main():
    root = Path(__file__).resolve().parent / 'results/mechanism_audit'
    out = root / 'anchor_identification_summary.json'
    if out.exists():
        raise FileExistsError(out)
    names = ['anchor_source6_slot7_quality_3000', 'anchor_source7_slot6_quality_3000',
             'anchor_own_seed0_quality_3000', 'anchor_equal_seed0_quality_3000',
             'anchor_equal_seed1_quality_3000', 'anchor_own_seed1_quality_10000',
             'anchor_equal_seed1_quality_10000', 'anchor_own_seed0_quality_10000']
    data = {name: json.loads((root / f'{name}.json').read_text()) for name in names}
    reference_tokens = None
    for name, record in data.items():
        assert record['args']['seed'] == 20261111 and record['args']['n'] == 256
        for variant, model in record['models'].items():
            assert model['teacher'] == 'FMLM-B-LM1B' and model['donor'] == 5
            with np.load(root / f'{name}_{variant}.npz') as arr:
                current = arr['teacher_tokens']
                if reference_tokens is None:
                    reference_tokens = current.copy()
                assert np.array_equal(current, reference_tokens), (name, variant)
    cells = {
        (6, 6): data['anchor_own_seed0_quality_3000']['models']['anchor6'],
        (7, 7): data['anchor_own_seed0_quality_3000']['models']['anchor7'],
        (7, 6): data['anchor_source6_slot7_quality_3000']['models']['anchor7'],
        (6, 7): data['anchor_source7_slot6_quality_3000']['models']['anchor6'],
    }
    for (slot, source), cell in cells.items():
        assert cell['step'] == 3000 and cell['training_seed'] == 0
        assert cell['anchor_init'] == 'own'
        assert (cell['anchor_source'] if cell['anchor_source'] is not None else slot) == source
        assert cell['parameters']['whole_model'] == 59087930
    a = {key: np.asarray(cell['per_sequence_agreement']) for key, cell in cells.items()}
    contrasts = {
        'slot6_minus_slot7_averaged_over_sources': (a[6, 6] + a[6, 7] - a[7, 6] - a[7, 7]) / 2,
        'source6_minus_source7_averaged_over_slots': (a[6, 6] + a[7, 6] - a[6, 7] - a[7, 7]) / 2,
        'slot_by_source_interaction': a[6, 6] - a[7, 6] - a[6, 7] + a[7, 7],
        'slot_effect_given_source6': a[6, 6] - a[7, 6],
        'slot_effect_given_source7': a[6, 7] - a[7, 7],
    }
    summary = {
        'protocol': 'Fixed slot6/7 x original MLP6/7; donor5, seed0, 3000 steps. '
                    'Common fresh evaluation seed20261111, n256. Sequence bootstrap conditions '
                    'on fitted checkpoints; no claim of model-population uncertainty or equivalence.',
        'factorial': {key: interval(value) for key, value in contrasts.items()},
        'paired_quality_contrasts': {}, 'development_convergence': {},
        'quality': {name: {'teacher': d['teacher'], 'models': {
            v: {k: x for k, x in m.items() if not k.startswith('per_sequence')}
            for v, m in d['models'].items()}} for name, d in data.items()},
        'source_sha256': {f'{name}.json': hashlib.sha256((root / f'{name}.json').read_bytes()).hexdigest()
                          for name in names},
    }
    for name, record in data.items():
        if all(v in record['models'] for v in ('anchor6', 'anchor7')):
            m = record['models']
            summary['paired_quality_contrasts'][name] = interval(
                np.asarray(m['anchor6']['per_sequence_agreement']) - m['anchor7']['per_sequence_agreement'])

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    matrix = np.array([[cells[slot, source]['agreement'] for source in (6, 7)] for slot in (6, 7)])
    axes[0].imshow(matrix, cmap='Blues', vmin=.4, vmax=.65)
    for row in range(2):
        for col in range(2):
            axes[0].text(col, row, f'{100 * matrix[row, col]:.2f}%', ha='center', va='center', fontsize=14)
    axes[0].set(xticks=[0, 1], xticklabels=['MLP6', 'MLP7'], yticks=[0, 1], yticklabels=['Slot6', 'Slot7'],
                xlabel='Original teacher weight source', ylabel='Independent MLP location',
                title='2 x 2 control: same size and 3000 steps')
    for name, run, color in [('Own init / seed0', 'share_pilot_seed0', '#23699b'),
                             ('Own init / seed1', 'share_confirm_seed1', '#229b7b'),
                             ('Equal init / seed1', 'share_equal_seed1', '#cc7832')]:
        rows = []
        for step in (3000, 10000):
            arrays = [np.load(root / run / v / f'eval_step{step}.npz') for v in ('anchor6', 'anchor7')]
            assert np.array_equal(arrays[0]['teacher_tokens'], arrays[1]['teacher_tokens'])
            row = interval(arrays[0]['agreement'] - arrays[1]['agreement'])
            rows.append(row)
            for arr in arrays:
                arr.close()
        summary['development_convergence'][name] = dict(zip(('3000', '10000'), rows))
        y = np.array([r['mean'] for r in rows]) * 100
        lo, hi = np.array([r['ci95'] for r in rows]).T * 100
        axes[1].errorbar([3000, 10000], y, yerr=[y - lo, hi - y], marker='o', label=name, color=color, capsize=3)
    axes[1].axhline(0, color='gray', lw=1)
    axes[1].set(xticks=[3000, 10000], xlabel='Training steps', ylabel='Slot6 minus slot7 agreement (pp)',
                title='Matched development samples at each budget')
    axes[1].grid(alpha=.2)
    axes[1].legend(fontsize=8)
    fig.suptitle('Separating inherited MLP weights from reserved location')
    fig.savefig(root / 'anchor_identification.pdf')
    fig.savefig(root / 'anchor_identification.png', dpi=160)
    with out.open('x') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary['factorial'], indent=2))
    print(out)


if __name__ == '__main__':
    main()
