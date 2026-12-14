"""Summarize paired context cuts across the two ELF passes, not a time calibration."""
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent / 'results/mechanism_audit'
    out = root / 'elf_context_summary.json'
    if out.exists():
        raise FileExistsError(out)
    result = {'limit': 'Same input noise and endpoint, but different intervened representations and '
                       'downstream computation. A context cut is not an equal semantic-time intervention. '
                       'Earlier residual/prefix context persists. Agreement includes all positions.',
              'runs': {}}
    for seed in (41, 43):
        d = json.loads((root / f'elf_context_stages_seed{seed}.json').read_text())
        assert d['controls']['passed']
        assert all(v == 0 for v in d['controls']['max_abs_errors'].values())
        run = {'n': d['args']['n'], 'controls': d['controls'], 'cuts': {}}
        for cut in d['args']['cut_indices']:
            rows = {stage: np.asarray(d['metrics'][f'{stage}_no_new_context_after_{cut}/agreement']['per_sequence'])
                    for stage in ('denoiser', 'decoder')}
            delta = rows['decoder'] - rows['denoiser']
            rng = np.random.default_rng(20261111)
            samples = delta[rng.integers(0, len(delta), (5000, len(delta)))].mean(1)
            run['cuts'][str(cut)] = {'agreement': {k: float(v.mean()) for k, v in rows.items()},
                                    'decoder_minus_denoiser': float(delta.mean()),
                                    'paired_sequence_ci95': np.quantile(samples, [.025, .975]).tolist()}
        result['runs'][str(seed)] = run
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
