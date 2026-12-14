"""Re-evaluate the complete slot/source factorial after matched 10k adaptation."""
import argparse
import hashlib
import json

from pathlib import Path

import numpy as np

from depth_as_time.lib.paths import RESULTS


def interval(values):
    """Mean and 95% sequence-bootstrap interval (5,000 resamples, seed 20261111)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20261111)
    samples = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(samples, [.025, .975]).tolist(),
            'n_sequences': len(values)}


def main(root, out):
    if out.exists():
        raise FileExistsError(out)
    specs = {
        (6, 6): (root / 'anchor_own_seed0_quality_10000.json', 'anchor6'),
        (7, 7): (root / 'anchor_own_seed0_quality_10000.json', 'anchor7'),
        (7, 6): (root / 'source6_slot7_seed0_10000.json', 'anchor7'),
        (6, 7): (root / 'source7_slot6_seed0_10000.json', 'anchor6'),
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
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result['contrasts'], indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=RESULTS / 'mlp_factorial/lm1b',
                   help='directory with the eval_component_share.py outputs of slurm/mlp_factorial.sbatch')
    p.add_argument('--out', type=Path, help='default: <root>/factorial_10000_summary.json')
    a = p.parse_args()
    main(a.root, a.out or a.root / 'factorial_10000_summary.json')
