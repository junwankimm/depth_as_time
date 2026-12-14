"""Join only experiments sharing the same Gaussian input stream and source-clean scoring protocol."""
import json
from pathlib import Path

import numpy as np

from depth_as_time.audit_generation_quality import aggregate_ppl, paired_ppl_ratio

ROOT = Path(__file__).resolve().parent / 'results/compression_push'


def read(path):
    return json.loads(path.read_text())


def paired_delta(a, b):
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    draws = np.random.default_rng(61110).integers(0, len(delta), (5000, len(delta)))
    return {'mean': delta.mean().item(), 'ci95': np.quantile(delta[draws].mean(1), [.025, .975]).tolist()}


def join_halves(paths, key):
    halves = [read(p)['models'][key]['strict'] for p in paths]
    return aggregate_ppl(*(sum((h[field] for h in halves), []) for field in ('per_sequence_nll', 'per_sequence_count')))


def score_q5():
    folder = ROOT / 'quant'
    axis = read(folder / 'native_q5_axis.json')
    candidate = read(folder / 'native_q5_axis_quality.json')['models']['peak_axis']
    native_files = [folder / f'native_quality_{p}.json' for p in (64, 128)]
    shared_files = [folder / f'quality_{p}.json' for p in ('0_64', '64_128')]
    ref = {'native_q5': join_halves(native_files, 'native_q5'),
           'shared_q8': join_halves(shared_files, 'b8'),
           'teacher': join_halves(native_files, 'teacher')}
    acc = np.array(axis['per_sequence_agreement'])
    with np.load(folder / 'native_control_paired.npz') as old:
        comparisons = {k: {'agreement_difference': paired_delta(acc, old[k][:, 0]),
                           'ppl_ratio': paired_ppl_ratio(candidate['strict'], ref[k])} for k in ('native_q5', 'shared_q8')}
    return {'n': len(acc), 'seed': axis['seed'], 'agreement': float(acc.mean()),
            'kl': float(np.mean(axis['per_sequence_kl'])), 'ppl': candidate['strict']['ppl'],
            'repeat2': candidate['repeat2'], 'model_bytes': axis['model_bytes'], 'paired_comparisons': comparisons,
            'ppl_ratio_original': paired_ppl_ratio(candidate['strict'], ref['teacher'])}


def score_q4(ds):
    folder = ROOT / 'precision_transfer' / ds
    scores = read(folder / 'quality.json')['models']
    scores['transposed'] = read(folder / 'transposed_quality.json')['models']['transposed']
    t = scores['transposed']['strict']
    with np.load(folder / 'tokens.npz') as orig, np.load(folder / 'transposed_tokens.npz') as oriented:
        truth = orig['teacher']
        accuracy = {name: (orig[name] == truth).mean(1) for name in orig.files}
        accuracy['transposed'] = (oriented['transposed'] == truth).mean(1)
        for name, values in read(folder / 'storage_controls.json')['agreement'].items():
            accuracy[name] = np.array(values)
    return {'n': len(truth), 'seeds': [60401, 60402], 'agreement': {k: v.mean().item() for k, v in accuracy.items()},
            'ppl': {k: row['strict']['ppl'] for k, row in scores.items()},
            'repeat2': {k: row['repeat2'] for k, row in scores.items()},
            'axis_ppl_ratios': {k: paired_ppl_ratio(t, scores[k]['strict']) for k in ('uniform','transition','teacher')},
            'storage_agreement_contrast': (paired_delta(accuracy['shared_q6'], accuracy['transposed']) if ds == 'LM1B'
                                           else paired_delta(accuracy['block2_q8'], accuracy['transition']))}


if __name__ == '__main__':
    results = {'lm1b_native_q5_peak_axis': score_q5(), 'lm1b_native_q4': score_q4('LM1B'), 'owt_native_q4': score_q4('OWT')}
    (ROOT / 'paired_storage_quality.json').write_text(json.dumps(results, indent=2) + '\n')
