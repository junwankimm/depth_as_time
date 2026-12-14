"""Exploratory nearest-overall-fidelity comparison of the frozen four-budget grid."""
import hashlib
import json
from pathlib import Path

import numpy as np

from depth_as_time.summarize_lexical_type_control import matched, token_form


def main():
    root = Path(__file__).resolve().parent / 'results/continuation_20261103'
    out = root / 'matched_fidelity_sensitivity.json'
    if out.exists():
        raise FileExistsError(out)
    sources = [Path(__file__).resolve()]
    rows = {}
    for step in (10000, 30000, 60000, 100000):
        path = root / f'quality_seed1_{step}.json'
        sources.append(path)
        rows[step] = json.loads(path.read_text())['models']
    pairs = [{'anchor6_step': a, 'anchor7_step': b,
              'agreement_difference': rows[a]['anchor6']['agreement'] - rows[b]['anchor7']['agreement'],
              'kl_difference': rows[a]['anchor6']['kl'] - rows[b]['anchor7']['kl']}
             for a in rows for b in rows]
    chosen = min(pairs, key=lambda p: abs(p['agreement_difference']))
    cov = root / 'commit_lm1b_seed20261117.npz'
    sources.append(cov)
    with np.load(cov) as data:
        y, commit, confidence = (data[k] for k in ('y', 'commit', 'confidence'))
    correct = []
    for variant in ('anchor6', 'anchor7'):
        path = root / f'quality_seed1_{chosen[variant + "_step"]}_{variant}.npz'
        sources.append(path)
        with np.load(path) as data:
            np.testing.assert_array_equal(y, data['teacher_tokens'])
            correct.append(data['student_tokens'] == y)
    delta = correct[0].astype(float) - correct[1]
    np.testing.assert_allclose(delta.mean(), chosen['agreement_difference'], rtol=0, atol=1e-15)
    rng = np.random.default_rng(20261119)
    seq_delta = delta.mean(1)
    ci = np.quantile(seq_delta[rng.integers(len(y), size=(5000, len(y)))].mean(1), [.025, .975])
    vocab = Path('/ddn/scratch/nyu/awg4562/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt')
    words = vocab.read_text().splitlines()
    assert len(words) == 30522
    sources.append(vocab)
    generated = root.parent / 'mechanism_audit/share_pilot_seed0/all/initial.npz'
    real = root / 'lm1b_real_reference/reference_tokens.npz'
    with np.load(generated) as data:
        calibration_n = len(data['teacher_tokens'])
    sensitivities = {}
    for label, path, key in [('generated', generated, 'teacher_tokens'), ('real', real, 'tokens')]:
        sources.append(path)
        with np.load(path) as data:
            calibration = data[key][:calibration_n]
        assert calibration.shape == (calibration_n, 128)
        frequency = np.bincount(calibration.reshape(-1), minlength=30522)[y]
        for form in (False, True):
            forms = np.array([token_form(w) for w in words]) if form else np.zeros(30522, dtype=int)
            sensitivities[f'{label}_frequency_form{int(form)}'] = matched(delta, y, commit, confidence, frequency, forms)
    primary = root / 'commit_matched_fidelity_a6_10000_a7_60000.json'
    sources.append(primary)
    np.testing.assert_allclose(sensitivities['generated_frequency_form0']['contrast'],
                               json.loads(primary.read_text())['joint_matched']['5']['contrast'])
    result = {'protocol': 'Exploratory closest overall-agreement pair among all16 anchor6/7 comparisons '
              'from four archived budgets, selected after observing evaluation metrics. No interpolation, '
              'new training, or claim of equal KL/budget. Intervals condition on this selected pair and '
              'are not adjusted for selection. Selectivity uses the existing within-sequence overlap '
              'analysis; all16 candidate pairs are retained.',
              'pairs': pairs, 'selected': chosen, 'overall_difference_ci95_conditional': ci.tolist(),
              'frequency_reference_shape': [calibration_n, 128],
              'sensitivity': sensitivities,
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'selected': chosen, 'overall_ci': ci.tolist(), 'sensitivity': sensitivities}, indent=2))


if __name__ == '__main__':
    main()
