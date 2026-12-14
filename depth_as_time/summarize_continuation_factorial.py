"""Re-evaluate the complete slot/source factorial after matched 10k adaptation."""
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_as_time.summarize_anchor_identification import interval


def main():
    base = Path(__file__).resolve().parent / 'results'
    old, new = base / 'mechanism_audit', base / 'continuation_20261103'
    out = new / 'factorial_10000_summary.json'
    if out.exists():
        raise FileExistsError(out)
    specs = {
        (6, 6): (old / 'anchor_own_seed0_quality_10000.json', 'anchor6'),
        (7, 7): (old / 'anchor_own_seed0_quality_10000.json', 'anchor7'),
        (7, 6): (new / 'source6_slot7_seed0_10000.json', 'anchor7'),
        (6, 7): (new / 'source7_slot6_seed0_10000.json', 'anchor6'),
    }
    reference, arrays, cells, hashes = None, {}, {}, {}
    for (slot, source), (path, variant) in specs.items():
        data = json.loads(path.read_text())
        model = data['models'][variant]
        assert data['args']['seed'] == 20261111 and data['args']['n'] == 256
        assert model['step'] == 10000 and model['training_seed'] == 0
        assert model['teacher'] == 'FMLM-B-LM1B' and model['donor'] == 5
        assert model['anchor_init'] == 'own'
        assert (model['anchor_source'] if model['anchor_source'] is not None else slot) == source
        assert model['parameters']['whole_model'] == 59087930
        tokens = path.with_name(path.stem + '_' + variant + '.npz')
        with np.load(tokens) as saved:
            current = saved['teacher_tokens']
            if reference is None:
                reference = current.copy()
            assert np.array_equal(reference, current), str(path)
        arrays[slot, source] = np.asarray(model['per_sequence_agreement'])
        cells[f'slot{slot}_source{source}'] = {
            key: model[key] for key in ('agreement', 'kl', 'entropy', 'step', 'parameters')}
        cells[f'slot{slot}_source{source}']['source'] = str(path)
        for artifact in (path, tokens):
            hashes[str(artifact)] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    a = arrays
    contrasts = {
        'slot_source_interaction': a[6, 6] - a[7, 6] - a[6, 7] + a[7, 7],
        'slot6_minus_slot7_given_source6': a[6, 6] - a[7, 6],
        'slot6_minus_slot7_given_source7': a[6, 7] - a[7, 7],
        'own6_minus_own7': a[6, 6] - a[7, 7],
    }
    result = {
        'protocol': 'Fixed seed0 slot6/7 x source6/7, donor5, 10000 updates, identical capacity. '
                    'Same256 evaluation sequences seed20261111 and exactly equal original tokens. '
                    'Sequence bootstrap conditions on checkpoints; does not establish asymptotic '
                    'necessity or isolate location independently of inherited weights.',
        'cells': cells, 'contrasts': {k: interval(v) for k, v in contrasts.items()},
        'source_sha256': hashes,
    }
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    matrix = np.array([[a[slot, source].mean() for source in (6, 7)] for slot in (6, 7)])
    axes[0].imshow(matrix, vmin=.4, vmax=.65, cmap='Blues')
    for row, col in np.ndindex(matrix.shape):
        axes[0].text(col, row, f'{100 * matrix[row, col]:.2f}%', ha='center', va='center')
    axes[0].set(xticks=[0, 1], xticklabels=['MLP6', 'MLP7'], yticks=[0, 1],
                yticklabels=['Slot6', 'Slot7'], xlabel='Inherited MLP', ylabel='Independent slot',
                title='10k updates, identical capacity')
    previous = json.loads((old / 'anchor_identification_summary.json').read_text())
    points = [previous['factorial']['slot_by_source_interaction'], result['contrasts']['slot_source_interaction']]
    y = np.array([p['mean'] for p in points]) * 100
    low, high = np.array([p['ci95'] for p in points]).T * 100
    axes[1].errorbar([3000, 10000], y, yerr=[y-low, high-y], marker='o', capsize=4)
    axes[1].axhline(0, color='gray', lw=1)
    axes[1].set(xticks=[3000, 10000], xlabel='Training updates', ylabel='Interaction (percentage points)',
                title='Native pairing advantage persists')
    axes[1].grid(alpha=.2)
    fig.savefig(new / 'factorial_10000.pdf')
    fig.savefig(new / 'factorial_10000.png', dpi=160)
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result['contrasts'], indent=2))


if __name__ == '__main__':
    main()
