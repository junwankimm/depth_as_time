"""Fixed GPT2-feature MMD against independently sampled real LM1B held-out chunks."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def within_mean(kernel):
    n = len(kernel)
    if np.shape(kernel) != (n, n) or n < 2:
        raise ValueError('Need a square kernel with at least two samples')
    return (kernel.sum() - np.trace(kernel)) / (n * (n - 1))


def independent_mmd(xx, rr, xr):
    if xr.shape != (len(xx), len(rr)):
        raise ValueError('Independent cross kernel must include every generated-real pair')
    return float(within_mean(xx) + within_mean(rr) - 2 * xr.mean())


def conditional_contrast_se(aa, bb, ar_mean, br_mean):
    """Delete the same generated-noise pair; hold the independent real set fixed."""
    n = len(aa)
    if n < 3 or aa.shape != bb.shape or np.shape(ar_mean) != (n,) or np.shape(br_mean) != (n,):
        raise ValueError('Need at least three paired generated samples')
    h = aa - bb
    cross = ar_mean - br_mean
    total = h.sum() - np.trace(h)
    deleted = ((total - 2 * (h.sum(1) - np.diag(h))) / ((n-1)*(n-2))
               - 2 * (cross.sum() - cross) / (n-1))
    return float(np.sqrt((n-1)/n * np.sum((deleted-deleted.mean())**2)))


def model_variants(rows):
    """Metric summaries coexist with model rows in preservation manifests."""
    names = [name for name, row in rows.items() if isinstance(row, dict) and 'source_model' in row]
    if not names:
        raise ValueError('Preservation manifest contains no generated model rows')
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--preservation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Feature extraction requires Slurm')
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import transformers
    from depth_as_time.probe_generation_distribution import squared_distances
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    if (a.out / 'summary.json').exists():
        raise FileExistsError(a.out / 'summary.json')
    a.out.mkdir(parents=True, exist_ok=True)
    raw = json.loads(a.preservation.read_text())
    protocol = raw['feature_protocol']
    preprocessing_path = a.reference.with_name('preprocessing_manifest.json')
    preprocessing = json.loads(preprocessing_path.read_text())
    with np.load(a.reference) as data:
        ids = data['tokens']
    if ids.shape != (2048, 128) or preprocessing['literal_eos_id'] != 101:
        raise ValueError('Expected the declared2048 literal-wrapped real LM1B reference')
    cache_path = a.out / 'reference_features.npz'
    cache_meta = {'feature_protocol': protocol, 'tokens_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
                  'preprocessing_manifest_sha256': hashlib.sha256(preprocessing_path.read_bytes()).hexdigest()}
    if cache_path.exists():
        with np.load(cache_path) as saved:
            if json.loads(str(saved['metadata'])) != cache_meta:
                raise ValueError('Real-feature cache provenance mismatch')
            real = saved['features']
    else:
        source = transformers.AutoTokenizer.from_pretrained('google-bert/bert-base-uncased', local_files_only=True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(protocol['model'], revision=protocol['model_revision'],
                                                                local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'right'
        texts = source.batch_decode(ids, skip_special_tokens=True)
        encoded = tokenizer(texts, return_tensors='pt', return_token_type_ids=False, padding=True,
                            truncation=True, max_length=128)
        lengths = encoded['attention_mask'].sum(1).numpy()
        if np.any(lengths == 0):
            raise ValueError('Empty cleaned real reference')
        model = transformers.AutoModelForCausalLM.from_pretrained(protocol['model'], revision=protocol['model_revision'],
                                                                  local_files_only=True).eval().cuda()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(ids), a.batch_size):
                x = encoded['input_ids'][start:start+a.batch_size].cuda()
                mask = encoded['attention_mask'][start:start+a.batch_size].cuda()
                h = model.transformer(input_ids=x, attention_mask=mask, use_cache=False,
                                      return_dict=True).last_hidden_state
                chunks.append(h[torch.arange(len(x), device='cuda'), mask.sum(1)-1].float().cpu().numpy())
        real = np.concatenate(chunks)
        temporary = cache_path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, features=real, lengths=lengths,
                            metadata=np.asarray(json.dumps(cache_meta, sort_keys=True)))
        temporary.replace(cache_path)
        del model
        torch.cuda.empty_cache()
    sigma2 = raw['sigma2']
    def kernel(x, y): return np.exp(-squared_distances(x, y)/(2*sigma2))
    rr = kernel(real, real)
    cache = {record['metadata']['tokens_sha256']: record for record in raw['feature_caches'].values()}
    def features(token_ids):
        record = cache[hashlib.sha256(token_ids.tobytes()).hexdigest()]
        with np.load(record['path']) as saved:
            if json.loads(str(saved['metadata'])) != record['metadata']:
                raise ValueError('Generated-feature cache provenance mismatch')
            return saved['features']
    result = {'protocol': 'Independent two-sample U-MMD: omit within-set self pairs, include ALL generated-real '
                  'cross pairs. Same GPT2 final-valid-token source-clean features and fixed original-calibration '
                  'bandwidth as preservation diagnostic. Distance to held-out real text in this feature/kernel, '
                  'not MAUVE or comprehensive quality. Paired generated-noise contrast jackknife holds real2048 '
                  'features fixed; reference-conditional SE only, not total uncertainty. No equality-null interval.',
              'sigma2': sigma2, 'feature_protocol': protocol, 'n_real': len(real),
              'preprocessing': preprocessing, 'job_id': os.environ['SLURM_JOB_ID'],
              'source_hashes': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (a.reference, a.preservation, preprocessing_path, Path(__file__))},
              'real_split_reference_n1024': independent_mmd(rr[:1024, :1024], rr[1024:, 1024:], rr[:1024, 1024:]),
              'evaluations': {}}
    original_ids = original = original_kernel = original_cross = None
    for path, models in raw['evaluations'].items():
        rows, kernels, cross_means = {}, {}, {}
        for variant in model_variants(models):
            token_path = Path(path).with_name(Path(path).stem + '_' + variant + '.npz')
            with np.load(token_path) as saved:
                if original_ids is None:
                    original_ids = saved['teacher_tokens'].copy()
                    original = features(original_ids)
                    original_kernel, original_cross = kernel(original, original), kernel(original, real)
                    result['original'] = {'n_generated': len(original),
                        'mmd2_u_to_real': independent_mmd(original_kernel, rr, original_cross)}
                elif not np.array_equal(original_ids, saved['teacher_tokens']):
                    raise ValueError('Generated-noise pairing mismatch across evaluations')
                x = features(saved['student_tokens'])
            xx, xr = kernel(x, x), kernel(x, real)
            point = independent_mmd(xx, rr, xr)
            rows[variant] = {'n_generated': len(x), 'mmd2_u_to_real': point,
                            'minus_original_mmd2': point-result['original']['mmd2_u_to_real'],
                            'minus_original_reference_conditional_paired_jackknife_se':
                                conditional_contrast_se(xx, original_kernel, xr.mean(1), original_cross.mean(1)),
                            'source_model': models[variant]['source_model']}
            kernels[variant], cross_means[variant] = xx, xr.mean(1)
        if 'anchor6' in rows and 'anchor7' in rows:
            rows['anchor6_minus_anchor7'] = {
                'mmd2_difference': rows['anchor6']['mmd2_u_to_real'] - rows['anchor7']['mmd2_u_to_real'],
                'reference_conditional_paired_jackknife_se': conditional_contrast_se(
                    kernels['anchor6'], kernels['anchor7'], cross_means['anchor6'], cross_means['anchor7'])}
        result['evaluations'][path] = rows
        print(path, {k: v.get('mmd2_u_to_real', v.get('mmd2_difference')) for k, v in rows.items()}, flush=True)
    (a.out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    (a.out / 'SUCCESS').touch()


if __name__ == '__main__': main()
