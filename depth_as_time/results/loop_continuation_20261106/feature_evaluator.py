"""GPT2-feature RBF-MMD preservation diagnostic; not MAUVE or real-text quality.

Bandwidth uses only independent calibration generations. Same-noise teacher and
student samples are paired, so all within-pair kernel terms are excluded from
the U-statistic. Bootstrap intervals are descriptive, not formal null tests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def squared_distances(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError('Expected two sample x feature matrices with equal width')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite feature values')
    return np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None] - 2 * x @ y.T, 0.)


def calibration_bandwidth(calibration):
    distances = squared_distances(calibration, calibration)
    sigma2 = float(np.median(distances[np.triu_indices(len(distances), 1)]))
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('Calibration requires nondegenerate independent features')
    return sigma2


def paired_kernel(x, y, sigma2):
    if np.shape(x) != np.shape(y) or len(x) < 2 or not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('Need aligned pairs, at least two sequences, and positive fixed bandwidth')
    kxx = np.exp(-squared_distances(x, x) / (2 * sigma2))
    kyy = np.exp(-squared_distances(y, y) / (2 * sigma2))
    kxy = np.exp(-squared_distances(x, y) / (2 * sigma2))
    # Retain H's diagonal for duplicate draws in the sequence bootstrap.
    return kxx + kyy - kxy - kxy.T


def weighted_u(h, weights):
    """U-statistic for bootstrap multiplicities; excludes resampled positions."""
    h, weights = np.asarray(h), np.asarray(weights, dtype=float)
    n = weights.sum(1)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or weights.shape[1] != len(h) or np.any(n < 2):
        raise ValueError('Need square paired kernel and valid sequence multiplicities')
    return ((weights @ h * weights).sum(1) - weights @ np.diag(h)) / (n * (n - 1))


def summarize_kernel(h, n_boot=1000):
    n = len(h)
    point = float((h.sum() - np.trace(h)) / (n * (n - 1)))
    rng = np.random.default_rng(20261117)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    values = weighted_u(h, weights)
    return {'n_sequence_pairs': n, 'mmd2_u': point,
            'descriptive_sequence_bootstrap_ci95': np.quantile(values, [.025, .975]).tolist(),
            'bootstrap_replicates': n_boot, 'negative_estimates_retained': True}


def paired_mmd(x, y, sigma2, n_boot=1000):
    return summarize_kernel(paired_kernel(x, y, sigma2), n_boot)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluations', type=Path, nargs='+', required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--bootstrap', type=int, default=1000)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPT2 feature extraction requires a Slurm allocation')
    if (a.out / 'summary.json').exists():
        raise FileExistsError(a.out / 'summary.json')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    manifests = {str(path): json.loads(path.read_text()) for path in [a.calibration, *a.evaluations]}
    if manifests[str(a.calibration)]['args']['seed'] != 20261111:
        raise ValueError('Independent calibration must use archived seed20261111')
    tokenizers = {d['tokenizer'] for d in manifests.values()}
    if tokenizers != {'google-bert/bert-base-uncased'}:
        raise ValueError('This protocol is restricted to complete wrapped LM1B chunks')
    for path in a.evaluations:
        args = manifests[str(path)]['args']
        if args['seed'] not in [202611071, 202611091] or args['n'] != 1024:
            raise ValueError('Evaluate the declared loop-study fresh n1024 archives')
    a.out.mkdir(parents=True, exist_ok=True)
    feature_dir = a.out / 'features'
    feature_dir.mkdir(exist_ok=True)
    model = source_tokenizer = feature_tokenizer = None
    feature_protocol = {'model': 'openai-community/gpt2-large', 'model_revision':
                        '32b71b12589c2f8d625668d2335a01cac3249519',
                        'feature': 'final layer, last attention-mask-valid token, no feature normalization',
                        'text': 'full wrapped LM1B chunk; skip source special tokens; GPT2 truncate at native length',
                        'dtype': 'float32', 'version': 1}
    feature_records = {}

    def features(ids):
        nonlocal model, source_tokenizer, feature_tokenizer
        ids = np.asarray(ids)
        metadata = {**feature_protocol, 'shape': list(ids.shape), 'token_dtype': str(ids.dtype),
                    'tokens_sha256': hashlib.sha256(ids.tobytes()).hexdigest()}
        serialized = json.dumps(metadata, sort_keys=True)
        digest = hashlib.sha256(serialized.encode()).hexdigest()
        path = feature_dir / f'{digest}.npz'
        if path.exists():
            with np.load(path) as data:
                if str(data['metadata']) != serialized:
                    raise ValueError('Cached feature metadata mismatch')
                array, lengths = data['features'], data['lengths']
        else:
            import torch
            import transformers
            if model is None:
                source_tokenizer = transformers.AutoTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased', local_files_only=True)
                feature_tokenizer = transformers.AutoTokenizer.from_pretrained(
                    feature_protocol['model'], revision=feature_protocol['model_revision'], local_files_only=True)
                feature_tokenizer.pad_token = feature_tokenizer.eos_token
                feature_tokenizer.padding_side = 'right'
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    feature_protocol['model'], revision=feature_protocol['model_revision'],
                    local_files_only=True).eval().cuda()
            text = source_tokenizer.batch_decode(ids, skip_special_tokens=True)
            encoded = feature_tokenizer(text, return_tensors='pt', return_token_type_ids=False,
                                        padding=True, truncation=True, max_length=ids.shape[1])
            lengths = encoded['attention_mask'].sum(1).numpy()
            if np.any(lengths == 0):
                raise ValueError('Empty source-clean sequence has no final valid feature; do not silently drop pairs')
            chunks = []
            with torch.no_grad():
                for start in range(0, len(ids), a.batch_size):
                    x = encoded['input_ids'][start:start + a.batch_size].cuda()
                    mask = encoded['attention_mask'][start:start + a.batch_size].cuda()
                    hidden = model.transformer(input_ids=x, attention_mask=mask,
                                               use_cache=False, return_dict=True).last_hidden_state
                    index = mask.sum(1) - 1
                    chunks.append(hidden[torch.arange(len(x), device='cuda'), index].float().cpu().numpy())
            array = np.concatenate(chunks)
            temporary = path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, features=array, lengths=lengths, metadata=np.asarray(serialized))
            temporary.replace(path)
        feature_records[digest] = {'path': str(path), 'metadata': metadata,
                                   'feature_shape': list(array.shape), 'mean_gpt2_length': float(lengths.mean())}
        print('features', digest[:12], array.shape, flush=True)
        return array

    def load_tokens(path):
        teacher = None
        students = {}
        for variant in manifests[str(path)]['models']:
            with np.load(path.with_name(path.stem + '_' + variant + '.npz')) as data:
                if teacher is None:
                    teacher = data['teacher_tokens'].copy()
                elif not np.array_equal(teacher, data['teacher_tokens']):
                    raise ValueError('Teacher tokens differ across variants')
                students[variant] = data['student_tokens'].copy()
        return teacher, students

    calibration_ids, _ = load_tokens(a.calibration)
    if len(calibration_ids) != 256:
        raise ValueError('Expected n256 independent teacher calibration')
    sigma2 = calibration_bandwidth(features(calibration_ids))
    reference_ids = reference_features = None
    result = {'protocol': 'RBF k=exp(-squared_distance/(2*sigma2)); sigma2 is the median off-diagonal '
                          'squared feature distance of the independent n256 original calibration set. '
                          'Paired U-MMD2 excludes all i=j terms, including teacher/student same-noise pairs. '
                          'Sequence-pair bootstrap intervals are descriptive, not formal null p-values. '
                          'Negative finite-sample estimates retained. Fixed first512 subset for size-matched comparisons. '
                          'Measures distance to the FMLM2 target feature distribution, not real-text quality. The original_split_reference_n512 key denotes FMLM2 here; bandwidth still uses independent original1 calibration.',
              'calibration': str(a.calibration), 'sigma2': sigma2, 'feature_protocol': feature_protocol,
              'job_id': os.environ['SLURM_JOB_ID'], 'evaluations': {},
              'manifest_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in [a.calibration, *a.evaluations]}}
    for path in a.evaluations:
        teacher_ids, students = load_tokens(path)
        if reference_ids is None:
            reference_ids, reference_features = teacher_ids, features(teacher_ids)
            result['original_split_reference_n512'] = paired_mmd(reference_features[:512], reference_features[512:],
                                                                 sigma2, a.bootstrap)
            result['original_split_reference_n512']['pairing'] = 'Disjoint original samples; arbitrary positional pairing'
        elif not np.array_equal(reference_ids, teacher_ids):
            raise ValueError('Fresh teacher tokens differ across checkpoint evaluations')
        rows, matrices = {}, {}
        for variant, ids in students.items():
            h = paired_kernel(reference_features, features(ids), sigma2)
            matrices[variant] = h
            rows[variant] = {'n1024': summarize_kernel(h, a.bootstrap),
                             'n512': summarize_kernel(h[:512, :512], a.bootstrap),
                             'source_model': manifests[str(path)]['models'][variant]}
            # Keep scalar/model metadata, not a second copy of old per-sequence fidelity arrays.
            rows[variant]['source_model'] = {k: v for k, v in rows[variant]['source_model'].items()
                                             if not k.startswith('per_sequence')}
        if 'anchor6' in matrices and 'anchor7' in matrices:
            diff = matrices['anchor6'] - matrices['anchor7']
            rows['anchor6_minus_anchor7'] = {'n1024': summarize_kernel(diff, a.bootstrap),
                                            'n512': summarize_kernel(diff[:512, :512], a.bootstrap),
                                            'meaning': 'Difference of MMD2 to the common original; negative favors anchor6'}
        result['evaluations'][str(path)] = rows
        print(path, {v: r['n1024']['mmd2_u'] for v, r in rows.items()}, flush=True)
    result['feature_caches'] = feature_records
    with (a.out / 'summary.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    (a.out / 'SUCCESS').touch()


if __name__ == '__main__':
    main()
