"""Exploratory wordpiece-frequency analysis using independent calibration tokens.

Frequency is measured in a separate generated teacher sample, not a language
corpus or semantic annotation. Bins were chosen after initial quality inspection.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('quality', nargs='+', type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    report = {'interpretation': __doc__, 'runs': {}}
    for path in a.quality:
        quality = json.loads(path.read_text())
        if 'bert-base-uncased' not in quality['tokenizer']:
            raise ValueError('This analysis defines special IDs for the LM1B BERT tokenizer only')
        calibration = Path(quality['args']['run']) / 'anchor6/initial.npz'
        cal = np.load(calibration)['teacher_tokens']
        rows = {v: np.load(path.with_name(path.stem + '_' + v + '.npz')) for v in ('anchor6', 'anchor7')}
        target = rows['anchor6']['teacher_tokens']
        if not np.array_equal(target, rows['anchor7']['teacher_tokens']):
            raise ValueError('Comparisons need identical target sequences')
        frequency = np.bincount(cal.ravel(), minlength=30522)[target]
        valid = ~np.isin(target, [0, 100, 101, 102, 103])
        masks = {'unseen': frequency == 0, '1-2': (frequency >= 1) & (frequency <= 2),
                 '3-10': (frequency >= 3) & (frequency <= 10), 'over10': frequency > 10}
        bins = {}
        rng = np.random.default_rng(20261103)
        resample = rng.integers(0, len(target), (3000, len(target)))
        for label, mask in masks.items():
            mask &= valid
            count = mask.sum(1)
            correct = {v: ((r['student_tokens'] == target) & mask).sum(1) for v, r in rows.items()}
            delta = correct['anchor6'] - correct['anchor7']
            denom = count[resample].sum(1)
            boot = delta[resample].sum(1)[denom > 0] / denom[denom > 0]
            bins[label] = {'n_tokens': int(count.sum()),
                          'agreement': {v: float(c.sum() / count.sum()) for v, c in correct.items()},
                          'anchor6_minus_anchor7': float(delta.sum() / count.sum()),
                          'paired_sequence_bootstrap_ci95': np.quantile(boot, [.025, .975]).tolist()}
        report['runs'][str(path)] = {'quality_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                     'calibration': str(calibration), 'calibration_sequences': len(cal),
                                     'evaluation_sequences': len(target), 'bins': bins}
    with a.out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(a.out)


if __name__ == '__main__':
    main()
