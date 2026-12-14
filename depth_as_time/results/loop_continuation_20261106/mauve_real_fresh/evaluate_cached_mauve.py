"""Official MAUVE on verified cached GPT2 features; CPU only, fixed equal sample sizes.

Default seed25 is primary; seeds26/27 describe algorithm variation, not a CI.
All estimator settings are official defaults. Input text protocol is separately
fixed to source-clean native-length128 LM1B chunks, not a published benchmark.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import shutil
import time

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_features(path, expected_metadata, expected_shape):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata']))
        features, lengths = saved['features'], saved['lengths']
    if metadata != expected_metadata:
        raise ValueError(f'Feature cache metadata mismatch: {path}')
    if features.shape != tuple(expected_shape) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError(f'Invalid feature shape, dtype or values: {path}')
    if lengths.shape != (len(features),) or np.any(lengths < 1) or np.any(lengths > 128):
        raise ValueError(f'Invalid token lengths: {path}')
    return features, {'path': str(Path(path).resolve()), 'file_sha256': digest(path),
                      'feature_bytes_sha256': hashlib.sha256(features.tobytes()).hexdigest(),
                      'shape': list(features.shape), 'length_range': [int(lengths.min()), int(lengths.max())],
                      'mean_length': float(lengths.mean()), 'metadata': metadata}


def reference_halves(real, n=1024):
    if real.ndim != 2 or len(real) != 2 * n:
        raise ValueError('Real features must contain exactly two equal-sized reference halves')
    return real[:n].copy(), real[n:].copy()


def comparison_sets(reference, targets, preservation=False):
    comparisons = {'scores': (reference, targets)}
    if preservation:
        comparisons['generator_preservation_scores'] = (targets['original'],
            {key: value for key, value in targets.items() if key not in ('original', 'real_second_half')})
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preservation', type=Path, nargs='+', required=True,
                        help='Existing feature-distribution summary JSON(s), including cache manifests')
    parser.add_argument('--reference-cache', type=Path, required=True)
    parser.add_argument('--reference-summary', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--generator-preservation', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Use a new output directory; previous scores are immutable')
    import faiss
    import mauve
    from threadpoolctl import threadpool_limits, threadpool_info
    faiss.omp_set_num_threads(1)
    reference_summary = json.loads(args.reference_summary.read_text())
    protocol = reference_summary['feature_protocol']
    if protocol['model'] != 'openai-community/gpt2-large':
        raise ValueError('This protocol requires the cached GPT2-large features')
    token_path, = [Path(p) for p in reference_summary['source_hashes'] if p.endswith('/reference_tokens.npz')]
    preprocessing_path, = [Path(p) for p in reference_summary['source_hashes'] if p.endswith('/preprocessing_manifest.json')]
    for p in (token_path, preprocessing_path):
        if digest(p) != reference_summary['source_hashes'][str(p)]:
            raise ValueError(f'Real-reference source hash changed: {p}')
    with np.load(token_path, allow_pickle=False) as saved:
        real_tokens = saved['tokens']
    real_metadata = {'feature_protocol': protocol,
                     'tokens_sha256': hashlib.sha256(real_tokens.tobytes()).hexdigest(),
                     'preprocessing_manifest_sha256': digest(preprocessing_path)}
    real, real_record = load_features(args.reference_cache, real_metadata, (2048, 1280))
    reference, real_second = reference_halves(real)
    targets = {'real_second_half': real_second}
    target_records = {'real_second_half': {'reference_rows': [1024, 2048]}}
    source_hashes = {str(p.resolve()): digest(p) for p in
                     [*args.preservation, args.reference_cache, args.reference_summary, token_path, preprocessing_path, Path(__file__)]}
    original_tokens = None
    for summary_path in args.preservation:
        raw = json.loads(summary_path.read_text())
        if raw['feature_protocol'] != protocol:
            raise ValueError('Generated and real feature protocols differ')
        cache = {record['metadata']['tokens_sha256']: record for record in raw['feature_caches'].values()}
        def features(tokens):
            token_hash = hashlib.sha256(tokens.tobytes()).hexdigest()
            record = cache[token_hash]
            expected = {**protocol, 'tokens_sha256': token_hash, 'shape': list(tokens.shape), 'token_dtype': str(tokens.dtype)}
            if record['metadata'] != expected or tokens.shape != (1024, 128):
                raise ValueError('Generated token/cache provenance mismatch')
            return load_features(Path(record['path']), expected, (1024, 1280))
        for evaluation_path, models in raw['evaluations'].items():
            evaluation_path = Path(evaluation_path)
            if digest(evaluation_path) != raw['manifest_sha256'][str(evaluation_path)]:
                raise ValueError(f'Generation manifest hash mismatch: {evaluation_path}')
            source_hashes[str(evaluation_path)] = digest(evaluation_path)
            for variant, metadata in models.items():
                if 'source_model' not in metadata:
                    continue
                tokens_path = evaluation_path.with_name(evaluation_path.stem + '_' + variant + '.npz')
                with np.load(tokens_path, allow_pickle=False) as saved:
                    teacher_tokens, student_tokens = saved['teacher_tokens'], saved['student_tokens']
                if original_tokens is None:
                    original_tokens = teacher_tokens.copy()
                    targets['original'], target_records['original'] = features(original_tokens)
                elif not np.array_equal(original_tokens, teacher_tokens):
                    raise ValueError('Original tokens are not exactly equal across generated comparisons')
                label = evaluation_path.stem + '/' + variant
                if label in targets:
                    raise ValueError(f'Duplicate generated target: {label}')
                targets[label], target_records[label] = features(student_tokens)
                target_records[label]['source_model'] = metadata['source_model']
                source_hashes[str(tokens_path)] = digest(tokens_path)
    if original_tokens is None:
        raise ValueError('No generated model feature caches found')
    settings = dict(num_buckets='auto', pca_max_data=-1, kmeans_explained_var=.9,
                    kmeans_num_redo=5, kmeans_max_iter=500, divergence_curve_discretization_size=25,
                    mauve_scaling_factor=5, use_float64=False)
    signature = inspect.signature(mauve.compute_mauve)
    for key, value in settings.items():
        if signature.parameters[key].default != value:
            raise ValueError(f'Installed official default differs for {key}')
    official_source = Path(importlib.import_module('mauve.compute_mauve').__file__)
    result = {'protocol': __doc__, 'status': 'running', 'settings': settings, 'seeds': [25, 26, 27],
              'primary_seed': 25, 'reference_rows': [0, 1024], 'n_per_distribution': 1024,
              'feature_protocol': protocol, 'real_reference': real_record, 'targets': target_records,
              'source_hashes': source_hashes, 'original_tokens_identical_across_evaluations': True,
              'preprocessing': reference_summary['preprocessing'],
              'official_sources': ['https://github.com/krishnap25/mauve', 'https://arxiv.org/abs/2102.01454',
                                   'https://raw.githubusercontent.com/krishnap25/mauve/main/src/mauve/compute_mauve.py'],
              'official_implementation': {'path': str(official_source), 'sha256': digest(official_source)},
              'versions': {name: importlib.metadata.version(name) for name in
                           ('mauve-text', 'faiss-cpu', 'numpy', 'scipy', 'scikit-learn', 'joblib', 'threadpoolctl', 'cloudpickle', 'narwhals')},
              'uncertainty': 'Seed25 primary. Seeds26/27 measure algorithm variation on the SAME samples; no statistical confidence interval.',
              'generator_preservation_note': 'Optional comparison uses same-noise original/compressed pairs; '
                  'marginal samples are dependent across the two distributions. No independent n1024 original '
                  'baseline is available. This is original-generator preservation, not real-text quality.',
              'scores': {}}
    args.out.mkdir(parents=True)
    shutil.copy2(Path(__file__), args.out / Path(__file__).name)
    shutil.copy2(official_source, args.out / 'official_compute_mauve.py')
    start = time.monotonic()
    with threadpool_limits(limits=1):
        result['threadpools'] = threadpool_info()
        for comparison, (p_features, comparison_targets) in comparison_sets(reference, targets, args.generator_preservation).items():
            result[comparison] = {}
            for label, target in comparison_targets.items():
                result[comparison][label] = {}
                for seed in result['seeds']:
                    timer = time.monotonic()
                    score = mauve.compute_mauve(p_features=p_features, q_features=target, seed=seed, **settings)
                    result[comparison][label][str(seed)] = {
                        key: float(getattr(score, key)) for key in ('mauve', 'frontier_integral', 'mauve_star', 'frontier_integral_star')}
                    result[comparison][label][str(seed)].update(
                        num_buckets=int(score.num_buckets), p_hist=score.p_hist.tolist(), q_hist=score.q_hist.tolist(),
                        divergence_curve=score.divergence_curve.tolist(), seconds=time.monotonic()-timer)
                    temporary = args.out / 'summary.tmp.json'
                    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
                    temporary.replace(args.out / 'summary.json')
                    print(comparison, label, 'seed', seed, 'MAUVE', score.mauve, 'seconds', time.monotonic()-timer, flush=True)
    result.update(status='complete', total_seconds=time.monotonic()-start)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
